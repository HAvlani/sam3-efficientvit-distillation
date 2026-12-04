"""Standalone Protocol-Matched Evaluator for `SAM3StudentModel` (`--mode dev | full`).

Uses the exact datasets, RNG seeds, `InteractiveClicker` (`cv2.distanceTransform`), two-step unpadding,
and `CGF1Evaluator` / `COCOeval` protocols across `dev` and `full` benchmark suites with zero legacy `src/` imports
and zero inference heuristics.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import pickle
import random
import tempfile
import threading
import time
import zipfile
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import Dataset

from model import (
    AUTO_DATA_DIR,
    AUTO_REPOS_DIR,
    LazyZipReader,
    SAM3StudentModel,
    boxes_lb_to_orig_xyxy,
    build_sam3_tokenizer,
    collate_text_cache,
    cuda_supports_hw_bf16,
    ensure_repo_paths,
    fuse_eval_conv_bn,
    load_student_model,
    preprocess_letterbox,
    reset_leaked_cuda_autocast,
    unpack_grounding_outputs,
    unpad_mask_logits,
)

Image.MAX_IMAGE_PIXELS = None

_ZIP_LOCK = threading.Lock()
_KERNEL_3X3 = np.ones((3, 3), dtype=np.uint8)


def _make_lazy_zip_reader_threadsafe() -> None:
    """Ensure `LazyZipReader` opens an independent `ZipFile` handle per `(PID, thread_ident)`."""
    if getattr(LazyZipReader, "_threadsafe_patched", False):
        return

    def _get_zf_threadsafe(self: LazyZipReader) -> zipfile.ZipFile:
        pid = os.getpid()
        tid = threading.get_ident()
        zf_map: dict[int, zipfile.ZipFile] | None = self.__dict__.get("_thread_zfs")
        if zf_map is not None and self._pid == pid:
            zf = zf_map.get(tid)
            if zf is not None:
                return zf
        with _ZIP_LOCK:
            zf_map = self.__dict__.get("_thread_zfs")
            if zf_map is None or self._pid != pid:
                if zf_map is not None:
                    for old_zf in zf_map.values():
                        with contextlib.suppress(Exception):
                            old_zf.close()
                zf_map = {}
                if self._zf is not None:
                    main_tid = threading.main_thread().ident
                    if self._pid == pid and main_tid is not None:
                        zf_map[main_tid] = self._zf
                    else:
                        with contextlib.suppress(Exception):
                            self._zf.close()
                    self._zf = None
                self.__dict__["_thread_zfs"] = zf_map
                self._pid = pid
            elif len(zf_map) >= 8:
                alive = {t.ident for t in threading.enumerate() if t.ident is not None}
                for old_tid in [k for k in zf_map if k != tid and k not in alive]:
                    with contextlib.suppress(Exception):
                        zf_map.pop(old_tid).close()
            zf = zf_map.get(tid)
            if zf is None:
                zf = zipfile.ZipFile(self.zip_path, "r")
                zf_map[tid] = zf
            return zf

    def _close_threadsafe(self: LazyZipReader) -> None:
        with _ZIP_LOCK:
            zf_map: dict[int, zipfile.ZipFile] | None = self.__dict__.pop("_thread_zfs", None)
            if zf_map is not None:
                for old_zf in zf_map.values():
                    with contextlib.suppress(Exception):
                        old_zf.close()
            if self._zf is not None:
                with contextlib.suppress(Exception):
                    self._zf.close()
                self._zf = None

    def _getstate_threadsafe(self: LazyZipReader) -> dict[str, Any]:
        return {"zip_path": self.zip_path, "_zf": None, "_pid": None}

    LazyZipReader._get_zf = _get_zf_threadsafe  # type: ignore[method-assign]
    LazyZipReader.close = _close_threadsafe  # type: ignore[attr-defined]
    LazyZipReader.__getstate__ = _getstate_threadsafe  # type: ignore[attr-defined]
    LazyZipReader._threadsafe_patched = True  # type: ignore[attr-defined]


_make_lazy_zip_reader_threadsafe()


def _prefetch_iter(
    items: Iterable[Any],
    fn: Callable[[Any], Any],
    max_workers: int = 4,
    prefetch: int = 8,
) -> Iterator[Any]:
    """Bounded background prefetch iterator (`ThreadPoolExecutor`) preserving exact input order."""
    it = iter(items)
    if max_workers <= 0 or prefetch <= 0:
        for item in it:
            yield fn(item)
        return
    window = max(1, int(prefetch))
    queue: deque[Future[Any]] = deque()
    ex = ThreadPoolExecutor(max_workers=int(max_workers))
    try:
        for _ in range(window):
            try:
                nxt = next(it)
            except StopIteration:
                break
            queue.append(ex.submit(fn, nxt))
        while queue:
            fut = queue.popleft()
            res = fut.result()
            try:
                nxt = next(it)
            except StopIteration:
                pass
            else:
                queue.append(ex.submit(fn, nxt))
            yield res
    finally:
        for f in queue:
            f.cancel()
        ex.shutdown(wait=True, cancel_futures=True)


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
    mask_u8 = np.ascontiguousarray(np.asarray(mask, dtype=bool), dtype=np.uint8)
    h, w = mask_u8.shape
    out = np.zeros((h, w), dtype=bool)
    bx, by, bw, bh = cv2.boundingRect(mask_u8)
    if bw == 0 or bh == 0:
        return out
    img_diag = float(np.sqrt(h * h + w * w))
    dilation = max(1, int(round(dilation_ratio * img_diag)))
    sub = mask_u8[by : by + bh, bx : bx + bw]
    padded = cv2.copyMakeBorder(sub, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    eroded = cv2.erode(padded, _KERNEL_3X3, iterations=dilation, borderType=cv2.BORDER_CONSTANT, borderValue=0)[
        1 : bh + 1, 1 : bw + 1
    ]
    out[by : by + bh, bx : bx + bw] = (sub - eroded) > 0
    return out


def _compute_biou_with_gt_bd(pred_mask: np.ndarray, gt_bd: np.ndarray, dilation_ratio: float = 0.02) -> float:
    """Compute Boundary IoU in [0, 100] against a precomputed `gt_bd` boolean boundary mask."""
    pred_bd = _mask_to_boundary(pred_mask, dilation_ratio=dilation_ratio)
    inter = int(np.count_nonzero(pred_bd & gt_bd))
    union = int(np.count_nonzero(pred_bd | gt_bd))
    if union == 0:
        return 100.0 if inter == 0 else 0.0
    return 100.0 * float(inter) / float(union)


def compute_boundary_iou(pred_mask: np.ndarray, gt_mask: np.ndarray, dilation_ratio: float = 0.02) -> float:
    """Compute Boundary IoU (BIoU) in [0, 100] following HQ-SAM."""
    gt_bd = _mask_to_boundary(gt_mask, dilation_ratio=dilation_ratio)
    return _compute_biou_with_gt_bd(pred_mask, gt_bd, dilation_ratio=dilation_ratio)


def mask_to_bbox_xyxy(mask: np.ndarray) -> np.ndarray | None:
    """Return tight [x0, y0, x1, y1] float32 bounding box of a binary mask, or None if empty."""
    mask_u8 = np.ascontiguousarray(np.asarray(mask, dtype=bool), dtype=np.uint8)
    bx, by, bw, bh = cv2.boundingRect(mask_u8)
    if bw == 0 or bh == 0:
        return None
    return np.array([float(bx), float(by), float(bx + bw - 1), float(by + bh - 1)], dtype=np.float32)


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
    try:
        if isinstance(seg, list):
            if not seg:
                return None
            rle = mask_utils.merge(mask_utils.frPyObjects(seg, h, w))
        elif isinstance(seg, dict) and "counts" in seg:
            rle = seg if isinstance(seg["counts"], (bytes, str)) else mask_utils.frPyObjects(seg, h, w)
        else:
            return None
        m = mask_utils.decode(rle)
        if m is None:
            return None
        return np.any(m > 0, axis=2) if m.ndim == 3 else (m > 0)
    except Exception:
        return None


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
        reg_u8 = np.ascontiguousarray(region, dtype=np.uint8)
        bx, by, bw, bh = cv2.boundingRect(reg_u8)
        if bw == 0 or bh == 0:
            return 0.0, 0, 0
        sub = reg_u8[by : by + bh, bx : bx + bw]
        padded = cv2.copyMakeBorder(sub, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        dt = cv2.distanceTransform(padded, cv2.DIST_L2, 0)[1 : bh + 1, 1 : bw + 1]
        nc_sub = self._not_clicked[by : by + bh, bx : bx + bw]
        if not nc_sub.all():
            dt *= nc_sub
        flat_idx = int(dt.argmax())
        max_val = float(dt.flat[flat_idx])
        if max_val == 0.0:
            return 0.0, 0, 0
        ry, rx = divmod(flat_idx, bw)
        return max_val, bx + rx, by + ry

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
    """Dataset over `(zip_path, img_member, mask_member)` pairs with thread/process-safe ZipFile handles."""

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

    def close(self) -> None:
        for r in self._readers.values():
            if hasattr(r, "close"):
                r.close()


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
    return 40 if str(device).startswith("cuda") else 16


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


def build_eval_metadata(
    model: SAM3StudentModel,
    ckpt_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return canonical architecture metadata (`detr_layers`, `text_encoder`)."""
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
        "pixel_decoder_stages": int(getattr(model, "pixel_decoder_stages", ck.get("pixel_decoder_stages", 3))),
    }


def _autocast(device: str, amp_dtype: torch.dtype):
    if str(device).startswith("cuda"):
        return torch.autocast("cuda", dtype=amp_dtype, enabled=True, cache_enabled=False)
    return contextlib.nullcontext()


def _encode_mask_rle(mask_bin: np.ndarray) -> dict[str, Any]:
    rle = mask_utils.encode(np.asfortranarray(mask_bin.astype(np.uint8)))
    if isinstance(rle["counts"], bytes):
        rle["counts"] = rle["counts"].decode("utf-8")
    return rle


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
    return_oracle3: bool = False,
) -> tuple[np.ndarray, ...]:
    sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
    clicker = InteractiveClicker(gt_mask)
    cur_pred: np.ndarray | None = None
    cur_logits: torch.Tensor | None = None
    preds: list[np.ndarray] = []
    preds_1_all3: np.ndarray | None = None
    for k in (1, 2, 3):
        coords, labels = clicker.make_next_click(cur_pred)
        pts = coords.copy()
        pts[:, 0] *= sx
        pts[:, 1] *= sy
        pt_t = torch.from_numpy(pts).unsqueeze(0).to(device)
        lb_t = torch.from_numpy(labels.astype(np.int64)).unsqueeze(0).to(device)
        with torch.inference_mode(), _autocast(device, amp_dtype):
            m_k, iou_k = model.decode_interactive(
                emb2,
                hr_feats,
                points=(pt_t, lb_t),
                mask_input=None if k == 1 else cur_logits,
                multimask_output=(k == 1),
            )
        best = int(iou_k[0].argmax().item()) if k == 1 else 0
        cur_logits = m_k[:, best : best + 1].clamp(-32.0, 32.0)
        if k == 1 and return_oracle3:
            preds_1_all3 = unpad_mask_logits(m_k[0], nh, nw, h, w, img_size=model.img_size)
            cur_pred = preds_1_all3[best]
        else:
            cur_pred = unpad_mask_logits(m_k[0, best : best + 1], nh, nw, h, w, img_size=model.img_size)[0]
        preds.append(cur_pred)
    if return_oracle3:
        assert preds_1_all3 is not None
        return preds[0], preds[1], preds[2], preds_1_all3
    return preds[0], preds[1], preds[2]


def _decode_interactive_chunked(
    model: SAM3StudentModel,
    emb2: torch.Tensor,
    hr_feats: list[torch.Tensor],
    device: str,
    amp_dtype: torch.dtype,
    points: tuple[torch.Tensor, torch.Tensor] | None = None,
    boxes: torch.Tensor | None = None,
    mask_input: torch.Tensor | None = None,
    multimask_output: bool = True,
    max_inst_batch: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `model.decode_interactive` across `M` prompts on 1 image with bounded VRAM chunking."""
    m_cnt = int(points[0].shape[0]) if points is not None else int(boxes.shape[0])  # type: ignore[union-attr]
    step = max(1, int(max_inst_batch))
    if m_cnt <= step:
        with torch.inference_mode(), _autocast(device, amp_dtype):
            return model.decode_interactive(
                emb2, hr_feats, points=points, boxes=boxes, mask_input=mask_input, multimask_output=multimask_output
            )
    m_parts: list[torch.Tensor] = []
    iou_parts: list[torch.Tensor] = []
    with torch.inference_mode(), _autocast(device, amp_dtype):
        for s in range(0, m_cnt, step):
            e = min(m_cnt, s + step)
            pts_c = (points[0][s:e], points[1][s:e]) if points is not None else None
            box_c = boxes[s:e] if boxes is not None else None
            msk_c = mask_input[s:e] if mask_input is not None else None
            mk, ik = model.decode_interactive(
                emb2, hr_feats, points=pts_c, boxes=box_c, mask_input=msk_c, multimask_output=multimask_output
            )
            m_parts.append(mk)
            iou_parts.append(ik)
    return torch.cat(m_parts, dim=0), torch.cat(iou_parts, dim=0)


def _batched_stateful_3click(
    model: SAM3StudentModel,
    emb2: torch.Tensor,
    hr_feats: list[torch.Tensor],
    clickers: list[InteractiveClicker],
    init_clicks: list[tuple[np.ndarray, np.ndarray]] | None,
    nh: int,
    nw: int,
    h: int,
    w: int,
    device: str,
    amp_dtype: torch.dtype,
    cpu_pool: ThreadPoolExecutor | None = None,
    return_oracle3: bool = False,
    max_inst_batch: int = 64,
) -> tuple[np.ndarray, ...]:
    """Run `1-click`, `2-click`, and `3-click` decoding batched across all `M` instances `(M, h, w)`."""
    m_cnt = len(clickers)
    if m_cnt == 0:
        empty = np.zeros((0, h, w), dtype=bool)
        if return_oracle3:
            return empty, empty, empty, np.zeros((0, 3, h, w), dtype=bool)
        return empty, empty, empty
    sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
    cur_preds: np.ndarray | None = None
    cur_logits: torch.Tensor | None = None
    stage_preds: list[np.ndarray] = []
    preds_1_all3: np.ndarray | None = None

    for k in (1, 2, 3):
        if k == 1 and init_clicks is not None:
            clicks_k = init_clicks
        elif cpu_pool is not None and m_cnt >= 4:
            preds_prev = cur_preds
            clicks_k = list(
                cpu_pool.map(
                    lambda j: clickers[j].make_next_click(None if preds_prev is None else preds_prev[j]),
                    range(m_cnt),
                )
            )
        else:
            clicks_k = [
                clickers[j].make_next_click(None if cur_preds is None else cur_preds[j]) for j in range(m_cnt)
            ]

        pts = np.stack([c[0] for c in clicks_k], axis=0).astype(np.float32, copy=True)
        pts[:, :, 0] *= sx
        pts[:, :, 1] *= sy
        lbs = np.stack([c[1] for c in clicks_k], axis=0).astype(np.int64, copy=False)
        pt_t = torch.from_numpy(pts).to(device)
        lb_t = torch.from_numpy(lbs).to(device)

        m_k, iou_k = _decode_interactive_chunked(
            model,
            emb2,
            hr_feats,
            device,
            amp_dtype,
            points=(pt_t, lb_t),
            mask_input=None if k == 1 else cur_logits,
            multimask_output=(k == 1),
            max_inst_batch=max_inst_batch,
        )
        if k == 1:
            best = iou_k.argmax(dim=1)
            m_idx = torch.arange(m_cnt, device=m_k.device)
            best_logits = m_k[m_idx, best]
            cur_logits = best_logits.unsqueeze(1).clamp(-32.0, 32.0)
            if return_oracle3:
                c_slots = int(m_k.shape[1])
                preds_1_all3 = unpad_mask_logits(
                    m_k.reshape(m_cnt * c_slots, m_k.shape[-2], m_k.shape[-1]),
                    nh,
                    nw,
                    h,
                    w,
                    img_size=model.img_size,
                ).reshape(m_cnt, c_slots, h, w)
                cur_preds = preds_1_all3[np.arange(m_cnt), best.cpu().numpy()]
            else:
                cur_preds = unpad_mask_logits(best_logits, nh, nw, h, w, img_size=model.img_size)
        else:
            cur_logits = m_k[:, 0:1].clamp(-32.0, 32.0)
            cur_preds = unpad_mask_logits(m_k[:, 0], nh, nw, h, w, img_size=model.img_size)
        stage_preds.append(cur_preds)

    if return_oracle3:
        assert preds_1_all3 is not None
        return stage_preds[0], stage_preds[1], stage_preds[2], preds_1_all3
    return stage_preds[0], stage_preds[1], stage_preds[2]


def eval_interactive_coco(
    model: SAM3StudentModel,
    coco_gt: COCO,
    reader: LazyZipReader,
    img_ids: list[int],
    device: str,
    amp_dtype: torch.dtype,
    max_instances: int | None = None,
) -> dict[str, float]:
    ious_1, bious_1, ious_1_o3, ious_2, ious_3, bious_3, ious_box, bious_box = [], [], [], [], [], [], [], []
    count = 0
    img_size = model.img_size

    img_work: list[tuple[str, list[dict[str, Any]]]] = []
    for img_id in img_ids:
        im_info = coco_gt.loadImgs([img_id])[0]
        anns = [
            a
            for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id]))
            if a.get("iscrowd", 0) == 0 and a.get("area", 0) > 0
        ]
        if not anns:
            continue
        if max_instances is not None:
            anns = anns[:3]
        img_work.append((f"val2017/{im_info['file_name']}", anns))

    def _prep_interactive_image(entry: tuple[str, list[dict[str, Any]]]):
        member, anns = entry
        rgb = reader.read_rgb(member)
        x_s, (nh, nw), (h, w) = preprocess_letterbox(rgb, img_size=img_size)
        sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
        insts: list[tuple[np.ndarray, np.ndarray, InteractiveClicker, tuple[np.ndarray, np.ndarray], list[float]]] = []
        for ann in anns:
            gt = decode_coco_ann_mask(ann, h, w)
            if gt is None or not np.any(gt):
                continue
            gt_bd = _mask_to_boundary(gt)
            clicker = InteractiveClicker(gt)
            c1 = clicker.make_next_click(None)
            bx, by, bw, bh = ann["bbox"]
            insts.append((gt, gt_bd, clicker, c1, [bx * sx, by * sy, (bx + bw) * sx, (by + bh) * sy]))
        return x_s, (nh, nw), (h, w), insts

    with ThreadPoolExecutor(max_workers=4) as cpu_pool:
        for x_s, (nh, nw), (h, w), insts in _prefetch_iter(img_work, _prep_interactive_image, max_workers=4, prefetch=8):
            if max_instances is not None and count >= max_instances:
                break
            if not insts:
                continue
            if max_instances is not None and count + len(insts) > max_instances:
                insts = insts[: max_instances - count]

            x_dev = x_s.unsqueeze(0).to(device)
            with torch.inference_mode(), _autocast(device, amp_dtype):
                emb2, hr_feats = model.encode_vision_interactive(x_dev)

            clickers = [it[2] for it in insts]
            init_clicks = [it[3] for it in insts]
            preds_1, preds_2, preds_3, preds_1_all3 = _batched_stateful_3click(
                model,
                emb2,
                hr_feats,
                clickers,
                init_clicks,
                nh,
                nw,
                h,
                w,
                device,
                amp_dtype,
                cpu_pool=cpu_pool,
                return_oracle3=True,
            )

            boxes_t = torch.tensor([it[4] for it in insts], device=device, dtype=torch.float32)
            mb, _ = _decode_interactive_chunked(
                model, emb2, hr_feats, device, amp_dtype, boxes=boxes_t, multimask_output=False
            )
            preds_b = unpad_mask_logits(mb[:, 0], nh, nw, h, w, img_size=img_size)

            def _score_idx(j: int) -> tuple[float, float, float, float, float, float, float, float]:
                gt, gt_bd = insts[j][0], insts[j][1]
                m1, m2, m3, pb, m1_3 = preds_1[j], preds_2[j], preds_3[j], preds_b[j], preds_1_all3[j]
                i1 = compute_iou(m1, gt)
                o3 = max([i1, *(compute_iou(m1_3[c], gt) for c in range(m1_3.shape[0]))])
                return (
                    i1,
                    _compute_biou_with_gt_bd(m1, gt_bd),
                    o3,
                    compute_iou(m2, gt),
                    compute_iou(m3, gt),
                    _compute_biou_with_gt_bd(m3, gt_bd),
                    compute_iou(pb, gt),
                    _compute_biou_with_gt_bd(pb, gt_bd),
                )

            m_cnt = len(insts)
            scored = list(cpu_pool.map(_score_idx, range(m_cnt))) if m_cnt >= 4 else [_score_idx(j) for j in range(m_cnt)]
            for i1, b1, o3, i2, i3, b3, ib, bb in scored:
                ious_1.append(i1)
                bious_1.append(b1)
                ious_1_o3.append(o3)
                ious_2.append(i2)
                ious_3.append(i3)
                bious_3.append(b3)
                ious_box.append(ib)
                bious_box.append(bb)
            count += m_cnt
            if max_instances is not None and count >= max_instances:
                break

    return {
        "instances": count,
        "1pt_mIoU": round(float(np.mean(ious_1)), 2) if ious_1 else 0.0,
        "1pt_BIoU": round(float(np.mean(bious_1)), 2) if bious_1 else 0.0,
        "1pt_oracle3_mIoU": round(float(np.mean(ious_1_o3)), 2) if ious_1_o3 else 0.0,
        "2pt_mIoU": round(float(np.mean(ious_2)), 2) if ious_2 else 0.0,
        "3pt_mIoU": round(float(np.mean(ious_3)), 2) if ious_3 else 0.0,
        "3pt_BIoU": round(float(np.mean(bious_3)), 2) if bious_3 else 0.0,
        "box_mIoU": round(float(np.mean(ious_box)), 2) if ious_box else 0.0,
        "box_BIoU": round(float(np.mean(bious_box)), 2) if bious_box else 0.0,
    }


def eval_interactive_lvis(
    model: SAM3StudentModel,
    data_dir: Path,
    reader: LazyZipReader | None = None,
    device: str = "cpu",
    amp_dtype: torch.dtype = torch.float32,
    max_instances: int | None = None,
) -> dict[str, Any]:
    """Evaluate LVIS v1 Interactive (`Random(42)` 300-img, `4,398`-instance split) with rare/common/frequent breakdown."""
    lvis_path = data_dir / "datasets" / "annotations" / "lvis_v1_val.json"
    val_zip_path = data_dir / "datasets" / "val2017.zip"
    if not lvis_path.exists() or not val_zip_path.exists():
        return {}

    lvis = json.loads(lvis_path.read_text())
    own_reader = reader is None
    rd = LazyZipReader(str(val_zip_path)) if reader is None else reader
    try:
        va_names = set(rd.namelist())
        cat_freq = {c["id"]: str(c.get("frequency", "f")) for c in lvis["categories"]}
        im2anns: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for a in lvis["annotations"]:
            im2anns[a["image_id"]].append(a)

        valid_imgs, has_rare = [], []
        for im in lvis["images"]:
            fn = "val2017/" + im["coco_url"].split("/")[-1]
            if fn in va_names and im["id"] in im2anns:
                if any(cat_freq.get(a["category_id"]) == "r" for a in im2anns[im["id"]]):
                    has_rare.append((im, fn))
                else:
                    valid_imgs.append((im, fn))

        rng = random.Random(42)
        rng.shuffle(has_rare)
        rng.shuffle(valid_imgs)
        eval_imgs = (has_rare[:150] + valid_imgs[: (300 - min(150, len(has_rare)))])[:300]

        img_size = model.img_size
        metric_keys = ("i1", "b1", "o3", "i2", "i3", "b3", "ib", "bb")
        all_d: dict[str, list[float]] = {k: [] for k in metric_keys}
        by_freq: dict[str, dict[str, list[float]]] = {
            fk: {k: [] for k in metric_keys} for fk in ("r", "c", "f")
        }
        count = 0

        def _prep_lvis_int(entry: tuple[dict[str, Any], str]):
            im, fn = entry
            rgb = rd.read_rgb(fn)
            x_s, (nh, nw), (h, w) = preprocess_letterbox(rgb, img_size=img_size)
            sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
            insts: list[tuple[np.ndarray, np.ndarray, InteractiveClicker, tuple[np.ndarray, np.ndarray], list[float], str]] = []
            for ann in im2anns[im["id"]]:
                if ann.get("iscrowd", 0) != 0 or ann.get("area", 1.0) <= 0:
                    continue
                gt = decode_any_coco_seg(ann.get("segmentation"), h, w)
                if gt is None or not np.any(gt):
                    continue
                if "bbox" in ann and len(ann["bbox"]) == 4 and ann["bbox"][2] > 0 and ann["bbox"][3] > 0:
                    bx, by, bw, bh = ann["bbox"]
                    b_lb = [bx * sx, by * sy, (bx + bw) * sx, (by + bh) * sy]
                else:
                    tb = mask_to_bbox_xyxy(gt)
                    if tb is None:
                        continue
                    b_lb = [float(tb[0]) * sx, float(tb[1]) * sy, float(tb[2]) * sx, float(tb[3]) * sy]
                gt_bd = _mask_to_boundary(gt)
                clicker = InteractiveClicker(gt)
                c1 = clicker.make_next_click(None)
                fr = cat_freq.get(ann["category_id"], "f")
                insts.append((gt, gt_bd, clicker, c1, b_lb, fr if fr in by_freq else "f"))
            return x_s, (nh, nw), (h, w), insts

        with ThreadPoolExecutor(max_workers=4) as cpu_pool:
            for x_s, (nh, nw), (h, w), insts in _prefetch_iter(eval_imgs, _prep_lvis_int, max_workers=4, prefetch=8):
                if max_instances is not None and count >= max_instances:
                    break
                if not insts:
                    continue
                if max_instances is not None and count + len(insts) > max_instances:
                    insts = insts[: max_instances - count]

                x_dev = x_s.unsqueeze(0).to(device)
                with torch.inference_mode(), _autocast(device, amp_dtype):
                    emb2, hr_feats = model.encode_vision_interactive(x_dev)

                clickers = [it[2] for it in insts]
                init_clicks = [it[3] for it in insts]
                preds_1, preds_2, preds_3, preds_1_all3 = _batched_stateful_3click(
                    model,
                    emb2,
                    hr_feats,
                    clickers,
                    init_clicks,
                    nh,
                    nw,
                    h,
                    w,
                    device,
                    amp_dtype,
                    cpu_pool=cpu_pool,
                    return_oracle3=True,
                )

                boxes_t = torch.tensor([it[4] for it in insts], device=device, dtype=torch.float32)
                mb, _ = _decode_interactive_chunked(
                    model, emb2, hr_feats, device, amp_dtype, boxes=boxes_t, multimask_output=False
                )
                preds_b = unpad_mask_logits(mb[:, 0], nh, nw, h, w, img_size=img_size)

                def _score_lvis_idx(j: int) -> tuple[str, float, float, float, float, float, float, float, float]:
                    gt, gt_bd, _, _, _, fr = insts[j]
                    m1, m2, m3, pb, m1_3 = preds_1[j], preds_2[j], preds_3[j], preds_b[j], preds_1_all3[j]
                    i1 = compute_iou(m1, gt)
                    o3 = max([i1, *(compute_iou(m1_3[c], gt) for c in range(m1_3.shape[0]))])
                    return (
                        fr,
                        i1,
                        _compute_biou_with_gt_bd(m1, gt_bd),
                        o3,
                        compute_iou(m2, gt),
                        compute_iou(m3, gt),
                        _compute_biou_with_gt_bd(m3, gt_bd),
                        compute_iou(pb, gt),
                        _compute_biou_with_gt_bd(pb, gt_bd),
                    )

                m_cnt = len(insts)
                scored = (
                    list(cpu_pool.map(_score_lvis_idx, range(m_cnt)))
                    if m_cnt >= 4
                    else [_score_lvis_idx(j) for j in range(m_cnt)]
                )
                for fr, i1, b1, o3, i2, i3, b3, ib, bb in scored:
                    vals = (i1, b1, o3, i2, i3, b3, ib, bb)
                    fd = by_freq[fr]
                    for mk, mv in zip(metric_keys, vals):
                        all_d[mk].append(mv)
                        fd[mk].append(mv)
                count += m_cnt
                if max_instances is not None and count >= max_instances:
                    break
    finally:
        if own_reader and hasattr(rd, "close"):
            rd.close()

    def _pack_bucket(d: dict[str, list[float]]) -> dict[str, Any]:
        return {
            "instances": len(d["i1"]),
            "1pt_mIoU": round(float(np.mean(d["i1"])), 2) if d["i1"] else 0.0,
            "1pt_BIoU": round(float(np.mean(d["b1"])), 2) if d["b1"] else 0.0,
            "1pt_oracle3_mIoU": round(float(np.mean(d["o3"])), 2) if d["o3"] else 0.0,
            "2pt_mIoU": round(float(np.mean(d["i2"])), 2) if d["i2"] else 0.0,
            "3pt_mIoU": round(float(np.mean(d["i3"])), 2) if d["i3"] else 0.0,
            "3pt_BIoU": round(float(np.mean(d["b3"])), 2) if d["b3"] else 0.0,
            "box_mIoU": round(float(np.mean(d["ib"])), 2) if d["ib"] else 0.0,
            "box_BIoU": round(float(np.mean(d["bb"])), 2) if d["bb"] else 0.0,
        }

    return {
        **_pack_bucket(all_d),
        "by_frequency": {
            fname: _pack_bucket(by_freq[fk])
            for fk, fname in (("r", "rare"), ("c", "common"), ("f", "frequent"))
        },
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
    img_size = model.img_size
    results: dict[str, Any] = {}
    for sp_name in eval_splits:
        pairs = splits.get(sp_name, [])
        if not pairs:
            continue
        ds = HQSegZipDataset(pairs)

        def _prep_hq(idx: int):
            item = ds[idx]
            gt = item["gt_mask"]
            bbox = item["bbox"]
            if bbox is None or not np.any(gt):
                return None
            rgb = item["image"]
            x_s, (nh, nw), (h, w) = preprocess_letterbox(rgb, img_size=img_size)
            gt_bd = _mask_to_boundary(gt)
            clicker = InteractiveClicker(gt)
            c1 = clicker.make_next_click(None)
            return x_s, (nh, nw), (h, w), gt, gt_bd, bbox, clicker, c1

        c1_i, c1_o3, c2_i, c3_i, c3_b, bx_i, bx_b = [], [], [], [], [], [], []
        try:
            for prep in _prefetch_iter(range(len(ds)), _prep_hq, max_workers=4, prefetch=8):
                if prep is None:
                    continue
                x_s, (nh, nw), (h, w), gt, gt_bd, bbox, clicker, c1 = prep
                x_dev = x_s.unsqueeze(0).to(device)
                with torch.inference_mode(), _autocast(device, amp_dtype):
                    emb2, hr_feats = model.encode_vision_interactive(x_dev)
                p1, p2, p3, p1_all3 = _batched_stateful_3click(
                    model, emb2, hr_feats, [clicker], [c1], nh, nw, h, w, device, amp_dtype, return_oracle3=True
                )
                m1, m2, m3, m1_3 = p1[0], p2[0], p3[0], p1_all3[0]
                i1 = compute_iou(m1, gt)
                c1_i.append(i1)
                c1_o3.append(max([i1, *(compute_iou(m1_3[c], gt) for c in range(m1_3.shape[0]))]))
                c2_i.append(compute_iou(m2, gt))
                c3_i.append(compute_iou(m3, gt))
                c3_b.append(_compute_biou_with_gt_bd(m3, gt_bd))

                sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
                b_t = torch.tensor(
                    [[bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy]], device=device, dtype=torch.float32
                )
                with torch.inference_mode(), _autocast(device, amp_dtype):
                    mb, _ = model.decode_interactive(emb2, hr_feats, boxes=b_t, multimask_output=False)
                pb = unpad_mask_logits(mb[0, 0:1], nh, nw, h, w, img_size=img_size)[0]
                bx_i.append(compute_iou(pb, gt))
                bx_b.append(_compute_biou_with_gt_bd(pb, gt_bd))
        finally:
            ds.close()

        results[sp_name] = {
            "count": len(c1_i),
            "box_mIoU": round(float(np.mean(bx_i)), 2) if bx_i else 0.0,
            "box_BIoU": round(float(np.mean(bx_b)), 2) if bx_b else 0.0,
            "1click_mIoU": round(float(np.mean(c1_i)), 2) if c1_i else 0.0,
            "1click_oracle3_mIoU": round(float(np.mean(c1_o3)), 2) if c1_o3 else 0.0,
            "2click_mIoU": round(float(np.mean(c2_i)), 2) if c2_i else 0.0,
            "3click_mIoU": round(float(np.mean(c3_i)), 2) if c3_i else 0.0,
            "3click_BIoU": round(float(np.mean(c3_b)), 2) if c3_b else 0.0,
        }
    if results:
        vals = list(results.values())
        results["HQSeg_MacroAvg"] = {
            k: round(float(np.mean([v[k] for v in vals])), 2)
            for k in (
                "box_mIoU",
                "box_BIoU",
                "1click_mIoU",
                "1click_oracle3_mIoU",
                "2click_mIoU",
                "3click_mIoU",
                "3click_BIoU",
            )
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
) -> dict[str, Any]:
    """Evaluate COCO-80 `det`/`seg` AP (`>0.25` & ranked `top-100/img`) + exact `500`-img Exemplar & 1-Click Find-All."""
    chunk_sz = resolve_prompt_chunk(device, prompt_chunk)
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    cat_names = [c["name"] for c in cats]
    img_size = model.img_size
    s_f = float(img_size)

    with torch.inference_mode(), _autocast(device, amp_dtype):
        tok_cats = tokenizer(cat_names, context_length=32).to(device)
        cf, cm = model.text_encoder.forward_tokens(tok_cats)
        vf, vm = model.encode_visual_prompt(tokenizer)
        vf, vm = vf.to(device), vm.to(device)

    det_t25, seg_t25, det_ranked, seg_ranked = [], [], [], []
    ex_stats = {tau: {"all": [], "multi": [], "non_seed": [], "rec50": []} for tau in (0.50, 0.35)}
    cfa_stats = {tau: {"all": [], "multi": [], "non_seed": [], "rec50": []} for tau in (0.50, 0.35)}

    img_work: list[tuple[int, str, list[dict[str, Any]]]] = []
    for img_id in img_ids:
        im_info = coco_gt.loadImgs([img_id])[0]
        anns = [a for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id])) if not a.get("iscrowd", 0)]
        img_work.append((img_id, f"val2017/{im_info['file_name']}", anns))

    def _prep_coco_concept(entry: tuple[int, str, list[dict[str, Any]]]):
        img_id, member, anns = entry
        rgb = reader.read_rgb(member)
        x_s, (nh, nw), (h, w) = preprocess_letterbox(rgb, img_size=img_size)
        cat_insts: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
        for a in anns:
            m = decode_any_coco_seg(a.get("segmentation"), h, w)
            if m is None or int(m.sum()) < 36:
                continue
            bx, by, bw, bh = a["bbox"]
            if bw < 4 or bh < 4:
                continue
            cat_insts.setdefault(a["category_id"], []).append(
                (int(m.sum()), m, np.array([bx, by, bx + bw, by + bh], dtype=np.float32))
            )
        cat_prep = []
        for _, inst_list in cat_insts.items():
            inst_list.sort(key=lambda z: z[0], reverse=True)
            _, seed_gt, seed_xyxy = inst_list[0]
            gt_union = np.logical_or.reduce([z[1] for z in inst_list])
            is_multi = len(inst_list) >= 2
            gt_others = np.logical_or.reduce([z[1] for z in inst_list[1:]]) if is_multi else None
            c_pt, c_lb = InteractiveClicker(seed_gt).make_next_click(None)
            cat_prep.append((seed_gt, seed_xyxy, gt_union, is_multi, gt_others, c_pt, c_lb))
        return img_id, x_s, (nh, nw), (h, w), cat_prep

    for img_id, x_s, (nh, nw), (h, w), cat_prep in _prefetch_iter(
        img_work, _prep_coco_concept, max_workers=4, prefetch=8
    ):
        x_dev = x_s.unsqueeze(0).to(device)
        hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]
        with torch.inference_mode(), _autocast(device, amp_dtype):
            cfpn, emb2, hr_feats = model.encode_vision(x_dev)

        # 1. All-80-class COCO AP: collect top-20 per class + >score_thresh (top-25/class), decode union via O(1) seg head
        chunk_outs: list[tuple[int, dict[str, Any], torch.Tensor]] = []
        img_cands: list[tuple[float, int, int, int, list[float]]] = []
        t25_by_p: dict[int, set[int]] = {}
        with torch.inference_mode(), _autocast(device, amp_dtype):
            for s in range(0, len(cats), chunk_sz):
                e = min(len(cats), s + chunk_sz)
                out, _ = model.forward_grounding([cfpn[-1]], cf[:, s:e], cm[s:e], valid_hw56=hw56)
                _, _, probs, boxes_norm = unpack_grounding_outputs(out)
                probs_cpu = probs.cpu()
                boxes_cpu = boxes_norm.cpu()
                chunk_outs.append((s, out, probs_cpu))
                for bi in range(e - s):
                    p_idx = s + bi
                    cid = cats[p_idx]["id"]
                    pr_b = probs_cpu[bi]
                    bx_b = boxes_cpu[bi]
                    top_v, top_i = torch.topk(pr_b, k=20)
                    b_top_orig = boxes_lb_to_orig_xyxy(bx_b[top_i], nh, nw, h, w, img_size=img_size)
                    top_v_l, top_i_l = top_v.tolist(), top_i.tolist()
                    for j in range(20):
                        x1, y1, x2, y2 = b_top_orig[j].tolist()
                        img_cands.append(
                            (float(top_v_l[j]), p_idx, int(top_i_l[j]), cid, [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)])
                        )
                    t25_idx = torch.nonzero(pr_b > score_thresh, as_tuple=False).squeeze(-1)
                    if len(t25_idx) > 25:
                        t25_idx = t25_idx[torch.topk(pr_b[t25_idx], 25).indices]
                    if len(t25_idx) > 0:
                        t25_sorted = torch.sort(t25_idx).values
                        t25_list = t25_sorted.tolist()
                        b_t25_orig = boxes_lb_to_orig_xyxy(bx_b[t25_sorted], nh, nw, h, w, img_size=img_size)
                        for j_d, qi_d in enumerate(t25_list):
                            x1, y1, x2, y2 = b_t25_orig[j_d].tolist()
                            det_t25.append({
                                "image_id": img_id,
                                "category_id": cid,
                                "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                                "score": float(pr_b[qi_d].item()),
                            })
                        t25_by_p[p_idx] = set(t25_list)

            img_cands.sort(key=lambda z: z[0], reverse=True)
            cand_top100 = img_cands[:100]
            for sc, _, _, cid, bbox_xywh in cand_top100:
                det_ranked.append({"image_id": img_id, "category_id": cid, "bbox": bbox_xywh, "score": sc})

            need_by_chunk: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
            for _, p_idx, q_idx, _, _ in cand_top100:
                need_by_chunk[p_idx // chunk_sz][p_idx % chunk_sz].add(q_idx)
            for p_idx, q_set in t25_by_p.items():
                need_by_chunk[p_idx // chunk_sz][p_idx % chunk_sz].update(q_set)

            rle_lookup: dict[tuple[int, int], dict] = {}
            for ci_idx, (s_off, out_c, probs_c) in enumerate(chunk_outs):
                if ci_idx not in need_by_chunk:
                    continue
                loc_bis = sorted(need_by_chunk[ci_idx].keys())
                seg_c = model.decode_concept_masks(cfpn, out_c, prompt_indices=loc_bis)["pred_masks"]
                for li, loc_bi in enumerate(loc_bis):
                    p_idx = s_off + loc_bi
                    cid = cats[p_idx]["id"]
                    qs = sorted(need_by_chunk[ci_idx][loc_bi])
                    q_t = torch.tensor(qs, dtype=torch.long, device=device)
                    logits_q = seg_c[li, q_t]
                    masks_bin = unpad_mask_logits(logits_q, nh, nw, h, w, img_size=img_size)
                    t25_set = t25_by_p.get(p_idx, set())
                    for j, qi in enumerate(qs):
                        rle = _encode_mask_rle(masks_bin[j])
                        rle_lookup[(p_idx, qi)] = rle
                        if qi in t25_set:
                            seg_t25.append({
                                "image_id": img_id,
                                "category_id": cid,
                                "segmentation": rle,
                                "score": float(probs_c[loc_bi, qi].item()),
                            })

        for sc, p_idx, q_idx, cid, _ in cand_top100:
            seg_ranked.append({
                "image_id": img_id,
                "category_id": cid,
                "segmentation": rle_lookup[(p_idx, q_idx)],
                "score": sc,
            })

        # 2. Exact `Part B` 1-Box Exemplar & 1-Click Find-All across all category groups in `val2017[:500]`
        sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
        if cat_prep:
            def _to_cxcywh_lb(b_xyxy: np.ndarray) -> list[float]:
                x1n = max(0.0, min(1.0, (float(b_xyxy[0]) * sx) / s_f))
                x2n = max(0.0, min(1.0, (float(b_xyxy[2]) * sx) / s_f))
                y1n = max(0.0, min(1.0, (float(b_xyxy[1]) * sy) / s_f))
                y2n = max(0.0, min(1.0, (float(b_xyxy[3]) * sy) / s_f))
                return [0.5 * (x1n + x2n), 0.5 * (y1n + y2n), max(1e-4, x2n - x1n), max(1e-4, y2n - y1n)]

            n_cats = len(cat_prep)
            pts_seed = np.stack([cp[5] for cp in cat_prep], axis=0).astype(np.float32, copy=True)
            pts_seed[:, :, 0] *= sx
            pts_seed[:, :, 1] *= sy
            lbs_seed = np.stack([cp[6] for cp in cat_prep], axis=0).astype(np.int64, copy=False)
            p1_lb = torch.from_numpy(pts_seed).to(device)
            l1_lb = torch.from_numpy(lbs_seed).to(device)
            with torch.inference_mode(), _autocast(device, amp_dtype):
                m1_c, i1_c = model.decode_interactive(emb2, hr_feats, points=(p1_lb, l1_lb), multimask_output=True)
            best_c = i1_c.argmax(dim=1)
            c_idx = torch.arange(n_cats, device=m1_c.device)
            m_stu_seeds = unpad_mask_logits(m1_c[c_idx, best_c], nh, nw, h, w, img_size=img_size)

            cat_records = []
            box_batch_list = []
            for ci, (seed_gt, seed_xyxy, gt_union, is_multi, gt_others, c_pt, _) in enumerate(cat_prep):
                m_stu_seed = m_stu_seeds[ci]
                b_stu_seed = mask_to_bbox_xyxy(m_stu_seed)
                if b_stu_seed is None:
                    x0, y0 = float(c_pt[0, 0]), float(c_pt[0, 1])
                    b_stu_seed = np.array(
                        [max(0.0, x0 - 8.0), max(0.0, y0 - 8.0), min(float(w), x0 + 8.0), min(float(h), y0 + 8.0)],
                        dtype=np.float32,
                    )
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
                    _, _, pe_chunk, _ = unpack_grounding_outputs(oe_chunk)
                    pe_cpu = pe_chunk.cpu()
                    pos_mask = (pe_cpu > 0.35).any(dim=1).tolist()
                    pos_bi = [bi for bi, ok in enumerate(pos_mask) if ok]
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
                        pr_p = pe_cpu[bi]
                        k_i = torch.nonzero(pr_p > 0.35, as_tuple=False).squeeze(-1)
                        if len(k_i) > 25:
                            k_i = k_i[torch.topk(pr_p[k_i], 25).indices]
                        logits_ex = seg_by_bi[bi][k_i.to(device)]
                        mb = unpad_mask_logits(logits_ex, nh, nw, h, w, img_size=img_size)
                        sc_i = pr_p[k_i].numpy()
                        u35 = mb.any(axis=0)
                        u50 = mb[sc_i > 0.50].any(axis=0) if (sc_i > 0.50).any() else np.zeros((h, w), dtype=bool)
                        ex_unions.append((u50, u35))

            for ci, (seed_gt, gt_union, is_multi, gt_others, m_stu_seed) in enumerate(cat_records):
                ex_u50, ex_u35 = ex_unions[2 * ci]
                cf_u50_raw, cf_u35_raw = ex_unions[2 * ci + 1]
                for tau, u_ex, u_cf in (
                    (0.50, ex_u50, np.logical_or(cf_u50_raw, m_stu_seed)),
                    (0.35, ex_u35, np.logical_or(cf_u35_raw, m_stu_seed)),
                ):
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
    return {
        "det": run_coco_eval(coco_gt, det_t25, "bbox", img_ids),
        "seg": run_coco_eval(coco_gt, seg_t25, "segm", img_ids),
        "det_ranked_top100": run_coco_eval(coco_gt, det_ranked, "bbox", img_ids),
        "seg_ranked_top100": run_coco_eval(coco_gt, seg_ranked, "segm", img_ids),
        "exemplar_500": ex_out,
        "one_click_findall_500": cfa_out,
        "exemplar_mIoU_t50": ex_out["t0.50"]["all_union_mIoU"],
        "one_click_findall_mIoU_t50": cfa_out["t0.50"]["all_union_mIoU"],
    }


def eval_lvis_subset(
    model: SAM3StudentModel,
    data_dir: Path,
    reader: LazyZipReader,
    tokenizer,
    device: str,
    amp_dtype: torch.dtype,
    prompt_chunk: int | None = None,
) -> dict[str, Any]:
    """Exact `lvis_v1_val2017_300img` (`Random(42)` stratified 300 imgs, `1,253` queries) segmentation mask union mIoU."""
    chunk_sz = resolve_prompt_chunk(device, prompt_chunk)
    img_size = model.img_size
    lvis_path = data_dir / "datasets" / "annotations" / "lvis_v1_val.json"
    val_zip_path = data_dir / "datasets" / "val2017.zip"
    if not lvis_path.exists() or not val_zip_path.exists():
        return {}
    lvis = json.loads(lvis_path.read_text())
    with zipfile.ZipFile(val_zip_path, "r") as zf:
        va_names = set(zf.namelist())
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

    def _prep_lvis(entry: tuple[dict, str]):
        im, fn = entry
        rgb = reader.read_rgb(fn)
        h, w = rgb.shape[:2]
        cat_gt: dict[int, np.ndarray] = {}
        for a in im2anns[im["id"]]:
            m = decode_any_coco_seg(a.get("segmentation"), h, w)
            if m is not None and m.any():
                cid = a["category_id"]
                cat_gt[cid] = m if cid not in cat_gt else (cat_gt[cid] | m)
        if not cat_gt:
            return None
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=img_size)
        return x_s, (nh, nw), (h, w), cat_gt

    stats = {tau: {"all": [], "r": [], "c": [], "f": [], "rec50": []} for tau in (0.35, 0.50)}
    for prep in _prefetch_iter(eval_imgs, _prep_lvis, max_workers=4, prefetch=8):
        if prep is None:
            continue
        x_s, (nh, nw), (h, w), cat_gt = prep
        cids_im = sorted(cat_gt.keys())
        x_dev = x_s.unsqueeze(0).to(device)
        hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]
        with torch.inference_mode(), _autocast(device, amp_dtype):
            cfpn = model.encode_vision_concept(x_dev)
            for s in range(0, len(cids_im), chunk_sz):
                c_chunk = cids_im[s : s + chunk_sz]
                lf_im, lm_im = collate_text_cache([txt_map[c] for c in c_chunk])
                out, _ = model.forward_grounding([cfpn[-1]], lf_im, lm_im, valid_hw56=hw56)
                _, _, probs, _ = unpack_grounding_outputs(out)
                probs_cpu = probs.cpu()
                pos_mask = (probs_cpu > 0.35).any(dim=1).tolist()
                pos_bi = [bi for bi, ok in enumerate(pos_mask) if ok]
                seg_by_bi: dict[int, torch.Tensor] = {}
                if pos_bi:
                    seg_out = model.decode_concept_masks(cfpn, out, prompt_indices=pos_bi)["pred_masks"]
                    for li, bi in enumerate(pos_bi):
                        seg_by_bi[bi] = seg_out[li]

                for bi, cid in enumerate(c_chunk):
                    gt_u = cat_gt[cid]
                    fr = cat_meta[cid]["freq"]
                    if bi in seg_by_bi:
                        pr_b = probs_cpu[bi]
                        k_i = torch.nonzero(pr_b > 0.35, as_tuple=False).squeeze(-1)
                        if len(k_i) > 25:
                            k_i = k_i[torch.topk(pr_b[k_i], 25).indices]
                        logits_k = seg_by_bi[bi][k_i.to(device)]
                        mb = unpad_mask_logits(logits_k, nh, nw, h, w, img_size=img_size)
                        sc_i = pr_b[k_i].numpy()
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
) -> dict[str, Any]:
    """Exact `refcoco_val_500refs` (`Random(42)` shuffled 500 val refs) segmentation mask `top1_mIoU`, `cIoU`, `Pr50`."""
    chunk_sz = resolve_prompt_chunk(device, prompt_chunk)
    img_size = model.img_size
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

    def _prep_refcoco(entry: tuple[int, list[tuple[str, dict]]]):
        img_id, q_list = entry
        rgb = tr_reader.read_rgb(f"train2017/{img_id:012d}.jpg")
        x_s, (nh, nw), (h, w) = preprocess_letterbox(rgb, img_size=img_size)
        decoded_qs = [(sent, decode_any_coco_seg(ann.get("segmentation"), h, w)) for sent, ann in q_list]
        return x_s, (nh, nw), (h, w), decoded_qs

    top1_ious, u35_ious = [], []
    top1_inter, top1_union = 0.0, 0.0
    try:
        for x_s, (nh, nw), (h, w), decoded_qs in _prefetch_iter(
            list(refs_by_img.items()), _prep_refcoco, max_workers=4, prefetch=8
        ):
            x_dev = x_s.unsqueeze(0).to(device)
            hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]
            with torch.inference_mode(), _autocast(device, amp_dtype):
                cfpn = model.encode_vision_concept(x_dev)
                for s in range(0, len(decoded_qs), chunk_sz):
                    q_chunk = decoded_qs[s : s + chunk_sz]
                    sents = [q[0] for q in q_chunk]
                    gts = [q[1] for q in q_chunk]
                    tok = tokenizer(sents, context_length=32).to(device)
                    lf, lm = model.text_encoder.forward_tokens(tok)
                    out, _ = model.forward_grounding([cfpn[-1]], lf, lm, valid_hw56=hw56)
                    _, _, probs, _ = unpack_grounding_outputs(out)
                    probs_cpu = probs.cpu()
                    valid_bi = [bi for bi, gm in enumerate(gts) if gm is not None and gm.any()]
                    if not valid_bi:
                        continue
                    seg_out = model.decode_concept_masks(cfpn, out, prompt_indices=valid_bi)["pred_masks"]
                    for li, bi in enumerate(valid_bi):
                        gt_m = gts[bi]
                        pr_b = probs_cpu[bi]
                        top_i = int(pr_b.argmax().item())
                        k35_idx = torch.nonzero(pr_b > 0.35, as_tuple=False).squeeze(-1)
                        if len(k35_idx) > 15:
                            k35_idx = k35_idx[torch.topk(pr_b[k35_idx], 15).indices]
                        q_ids = sorted(set(k35_idx.tolist()) | {top_i})
                        q_t_cpu = torch.tensor(q_ids, dtype=torch.long)
                        logits_q = seg_out[li, q_t_cpu.to(device)]
                        mb = unpad_mask_logits(logits_q, nh, nw, h, w, img_size=img_size)
                        top_pos = q_ids.index(top_i)
                        m_top = mb[top_pos]
                        sc_sub = pr_b[q_t_cpu].numpy()
                        m_u35 = mb[sc_sub > 0.35].any(axis=0) if (sc_sub > 0.35).any() else m_top
                        top1_ious.append(compute_iou(m_top, gt_m))
                        top1_inter += float(np.logical_and(m_top, gt_m).sum())
                        top1_union += float(np.logical_or(m_top, gt_m).sum())
                        u35_ious.append(compute_iou(m_u35, gt_m))
    finally:
        if hasattr(tr_reader, "close"):
            tr_reader.close()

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
) -> dict[str, Any]:
    from sam3.eval.cgf1_eval import CGF1Evaluator

    chunk_sz = resolve_prompt_chunk(device, prompt_chunk)
    img_size = model.img_size
    gt_paths = [str(saco_dir / "annotations" / f"{split_name}_{t}.json") for t in ("a", "b", "c")]
    gt_a = json.loads(Path(gt_paths[0]).read_text())
    by_file: dict[str, list[dict]] = defaultdict(list)
    for im in gt_a["images"]:
        by_file[im["file_name"]].append(im)

    img_root = saco_dir / "images" / img_subdir
    valid_files = [(img_root / fname, entries) for fname, entries in by_file.items() if (img_root / fname).exists()]
    preds: list[dict] = []
    txt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    unique_phrases = list(dict.fromkeys(e["text_input"] for _, entries in valid_files for e in entries))
    with torch.inference_mode(), _autocast(device, amp_dtype):
        for s_p in range(0, len(unique_phrases), 64):
            batch_p = unique_phrases[s_p : s_p + 64]
            tok = tokenizer(batch_p, context_length=32).to(device)
            sf, sm = model.text_encoder.forward_tokens(tok)
            for i, p in enumerate(batch_p):
                txt_cache[p] = (sf[:, i : i + 1], sm[i : i + 1])

    def _get_txt(phrases: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        missing = [p for p in dict.fromkeys(phrases) if p not in txt_cache]
        if missing:
            tok = tokenizer(missing, context_length=32).to(device)
            sf, sm = model.text_encoder.forward_tokens(tok)
            for i, p in enumerate(missing):
                txt_cache[p] = (sf[:, i : i + 1], sm[i : i + 1])
        return collate_text_cache([txt_cache[p] for p in phrases])

    def _prep_saco(item: tuple[Path, list[dict]]):
        img_path, entries = item
        with Image.open(img_path) as im_pil:
            rgb = np.asarray(im_pil.convert("RGB"), dtype=np.uint8)
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=img_size)
        return x_s, (nh, nw), entries

    for x_s, (nh, nw), entries in _prefetch_iter(valid_files, _prep_saco, max_workers=4, prefetch=8):
        x_dev = x_s.unsqueeze(0).to(device)
        hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]
        with torch.inference_mode(), _autocast(device, amp_dtype):
            cfpn = model.encode_vision_concept(x_dev)
            for s in range(0, len(entries), chunk_sz):
                chunk = entries[s : s + chunk_sz]
                lf, lm = _get_txt([e["text_input"] for e in chunk])
                out, _ = model.forward_grounding([cfpn[-1]], lf, lm, valid_hw56=hw56)
                _, _, probs, _ = unpack_grounding_outputs(out)
                probs_cpu = probs.cpu()
                pos_mask = (probs_cpu >= score_cutoff).any(dim=1).tolist()
                pos_bi = [bi for bi, ok in enumerate(pos_mask) if ok]
                if not pos_bi:
                    continue
                seg_out = model.decode_concept_masks(cfpn, out, prompt_indices=pos_bi)["pred_masks"]
                for li, bi in enumerate(pos_bi):
                    entry = chunk[bi]
                    eh, ew = int(entry["height"]), int(entry["width"])
                    pr_b = probs_cpu[bi]
                    k_idx = torch.nonzero(pr_b >= score_cutoff, as_tuple=False).squeeze(-1)
                    if len(k_idx) > 25:
                        k_idx = k_idx[torch.topk(pr_b[k_idx], 25).indices]
                    logits_k = seg_out[li, k_idx.to(device)]
                    masks_bin = unpad_mask_logits(logits_k, nh, nw, eh, ew, img_size=img_size)
                    for j, qi in enumerate(k_idx.tolist()):
                        rle = _encode_mask_rle(masks_bin[j])
                        bbox_xywh = [float(v) for v in mask_utils.toBbox(rle).tolist()]
                        preds.append({
                            "image_id": entry["id"],
                            "category_id": 1,
                            "bbox": bbox_xywh,
                            "segmentation": rle,
                            "score": float(pr_b[qi].item()),
                        })

    ev = CGF1Evaluator(gt_path=gt_paths, iou_type="segm", verbose=False)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as tf:
        json.dump(preds, tf)
        pred_file = tf.name
    try:
        by_thr: dict[str, dict[str, float]] = {}
        for thr in eval_thresholds:
            for ce in ev.coco_evals:
                ce.threshold = float(thr)
            res = ev.evaluate(pred_file)
            by_thr[f"t{thr:.2f}"] = {
                "cgF1": round(res.get("cgF1_eval_segm_cgF1", 0.0) * 100.0, 2),
                "cgF1_50": round(res.get("cgF1_eval_segm_cgF1@0.5", 0.0) * 100.0, 2),
                "pos_micro_F1": round(res.get("cgF1_eval_segm_positive_micro_F1", 0.0) * 100.0, 2),
                "pos_macro_F1": round(res.get("cgF1_eval_segm_positive_macro_F1", 0.0) * 100.0, 2),
                "IL_MCC": round(res.get("cgF1_eval_segm_IL_MCC", 0.0) * 100.0, 2),
                "IL_FPR": round(res.get("cgF1_eval_segm_IL_FPR", 0.0) * 100.0, 2),
            }
    finally:
        os.unlink(pred_file)

    t50 = by_thr.get("t0.50", next(iter(by_thr.values())))
    out_s: dict[str, Any] = {"n_unique_imgs": len(by_file), "n_pairs": len(gt_a["images"]), "n_preds": len(preds), **t50}
    if len(by_thr) > 1:
        out_s["by_threshold"] = by_thr
    return out_s


_SACO_TEST_SPLITS: tuple[str, ...] = ("sa1b_test", "attributes_test", "metaclip_test")
_SACO_METRIC_KEYS: tuple[str, ...] = ("cgF1", "cgF1_50", "pos_micro_F1", "pos_macro_F1", "IL_MCC", "IL_FPR")


def _summarize_saco_macro_avg(
    saco_out: Mapping[str, Any],
    tau_star: float,
) -> tuple[dict[str, float], dict[str, float]] | None:
    """Compute `Macro_Avg_t0.50` and `Macro_Avg_calibrated` across evaluated SA-Co/Gold test splits."""
    splits = [saco_out[s] for s in _SACO_TEST_SPLITS if isinstance(saco_out.get(s), Mapping)]
    if not splits:
        return None
    cal_key = f"t{float(tau_star):.2f}"
    t50_dicts = [sp.get("by_threshold", {}).get("t0.50", sp) for sp in splits]
    cal_dicts = [sp.get("by_threshold", {}).get(cal_key, t50_d) for sp, t50_d in zip(splits, t50_dicts)]
    n_sp = float(len(splits))
    macro_t50 = {mk: round(sum(float(d[mk]) for d in t50_dicts) / n_sp, 2) for mk in _SACO_METRIC_KEYS}
    macro_cal = {mk: round(sum(float(d[mk]) for d in cal_dicts) / n_sp, 2) for mk in _SACO_METRIC_KEYS}
    return macro_t50, macro_cal


def bench_latency(model: SAM3StudentModel, tokenizer, device: str, amp_dtype: torch.dtype, runs: int = 25) -> dict[str, Any]:
    x = torch.randn(1, 3, model.img_size, model.img_size, device=device)
    tok = tokenizer(["person"], context_length=32).to(device)
    mid = float(model.img_size) * 0.5
    pt = (torch.tensor([[[mid, mid]]], device=device), torch.ones((1, 1), device=device, dtype=torch.int64))
    hw56 = [(max(1, round(model.grid_size * 0.75)), model.grid_size)]

    def _sync():
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        elif device == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()

    if str(device).startswith("cuda"):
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
        cfpn_c = model.encode_vision_concept(x) if hasattr(model, "encode_vision_concept") else cfpn
        t_txt = _t(lambda: model.text_encoder.forward_tokens(tok))
        t_grd = _t(lambda: model.forward_grounding([cfpn_c[-1]], lf, lm, valid_hw56=hw56))
        t_cseg = _t(lambda: model.decode_concept_masks(cfpn_c, out, prompt_indices=[0]))
        t_idec = _t(lambda: model.decode_interactive(emb2, hrs, points=pt, multimask_output=True))
        # UniversalSegmentationHead decodes ALL 200 queries in O(1); slice K=1..100 to verify constant latency!
        many_obj = {f"K={k}": _t(lambda k=k: model.decode_concept_masks(cfpn_c, out, prompt_indices=[0])["pred_masks"][:, :k]) for k in (1, 10, 50, 100)}

    return {
        "device": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else device,
        "amp_dtype": str(amp_dtype).replace("torch.", ""),
        "backbone": getattr(model, "backbone_name", "efficientvit_l1"),
        "neck_variant": getattr(model, "neck_variant", "dual"),
        "detr_layers": f"{getattr(model, 'num_enc_layers', 6)}E/{getattr(model, 'num_dec_layers', 6)}D",
        "pixel_decoder_stages": int(getattr(model, "pixel_decoder_stages", 3)),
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
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if str(device).startswith("cuda") else 0.0,
    }


def run_dev_eval(
    model: SAM3StudentModel,
    tokenizer,
    data_dir: Path,
    saco_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    prompt_chunk: int | None = None,
    eval_lvis_interactive: bool = False,
) -> dict[str, Any]:
    chunk_sz = resolve_prompt_chunk(device, prompt_chunk)
    img_size = model.img_size
    s_f = float(img_size)
    coco_gt = COCO(str(data_dir / "datasets" / "annotations" / "instances_val2017.json"))
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    cat_names = [c["name"] for c in cats]
    cat_by_id = {c["id"]: c["name"] for c in cats}
    all_ids = sorted(coco_gt.getImgIds())
    test_500_files = {coco_gt.loadImgs([i])[0]["file_name"] for i in all_ids[:500]}
    dev_ids = all_ids[4500:4600]
    assert set(dev_ids).isdisjoint(set(all_ids[:500])), "dev_ids must be strictly disjoint from COCO-500 test split"
    reader = LazyZipReader(str(data_dir / "datasets" / "val2017.zip"))

    try:
        with torch.inference_mode(), _autocast(device, amp_dtype):
            sf_all, sm_all = model.text_encoder.forward_tokens(tokenizer(cat_names, context_length=32).to(device))
            vf, vm = model.encode_visual_prompt(tokenizer)
            vf, vm = vf.to(device), vm.to(device)

        rng = random.Random(77)
        pos_ious, pos_hit50, pos_pres, neg_fp35, neg_pres, ex_ious = [], [], [], [], [], []
        det_ranked, seg_ranked = [], []

        dev_work = []
        for img_id in dev_ids:
            im_info = coco_gt.loadImgs([img_id])[0]
            anns = [a for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id])) if a.get("iscrowd", 0) == 0]
            if not anns:
                continue
            gt_by_cat: dict[str, list[dict]] = defaultdict(list)
            for a in anns:
                gt_by_cat[cat_by_id[a["category_id"]]].append(a)
            pos_cats = set(list(gt_by_cat.keys())[:3])
            neg_cats = set(rng.sample([c for c in cat_names if c not in gt_by_cat], k=3))
            dev_work.append((img_id, f"val2017/{im_info['file_name']}", anns, gt_by_cat, pos_cats, neg_cats))

        def _prep_dev(item):
            img_id, member, anns, gt_by_cat, pos_cats, neg_cats = item
            rgb = reader.read_rgb(member)
            x_s, (nh, nw), (h, w) = preprocess_letterbox(rgb, img_size=img_size)
            return img_id, x_s, (nh, nw), (h, w), anns, gt_by_cat, pos_cats, neg_cats

        for img_id, x_s, (nh, nw), (h, w), anns, gt_by_cat, pos_cats, neg_cats in _prefetch_iter(
            dev_work, _prep_dev, max_workers=4, prefetch=8
        ):
            x_dev = x_s.unsqueeze(0).to(device)
            hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]

            img_cand = []
            chunk_outs = []
            with torch.inference_mode(), _autocast(device, amp_dtype):
                cfpn = model.encode_vision_concept(x_dev)
                for s in range(0, len(cats), chunk_sz):
                    e = min(len(cats), s + chunk_sz)
                    out, _ = model.forward_grounding([cfpn[-1]], sf_all[:, s:e], sm_all[s:e], valid_hw56=hw56)
                    pres, _, probs, bx = unpack_grounding_outputs(out)
                    pres_cpu = pres.cpu()
                    probs_cpu = probs.cpu()
                    bx_cpu = bx.cpu()
                    chunk_outs.append((s, out))
                    for bi in range(e - s):
                        p_idx = s + bi
                        cname, cid = cats[p_idx]["name"], cats[p_idx]["id"]
                        pr_b, bx_b = probs_cpu[bi], bx_cpu[bi]
                        top_v, top_i = torch.topk(pr_b, k=20)
                        b_top = boxes_lb_to_orig_xyxy(bx_b[top_i], nh, nw, h, w, img_size=img_size)
                        top_v_l, top_i_l = top_v.tolist(), top_i.tolist()
                        for j in range(20):
                            x1, y1, x2, y2 = b_top[j].tolist()
                            img_cand.append(
                                (float(top_v_l[j]), p_idx, int(top_i_l[j]), cid, [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)])
                            )
                        if cname in pos_cats:
                            k = pr_b > 0.35
                            b_k = boxes_lb_to_orig_xyxy(bx_b[k], nh, nw, h, w, img_size=img_size) if k.any() else np.zeros((0, 4))
                            iou = float(boxes_xyxy_to_gt_ious(b_k, [a["bbox"] for a in gt_by_cat[cname]]).max()) if len(b_k) > 0 else 0.0
                            pos_ious.append(iou)
                            pos_hit50.append(1.0 if iou >= 0.5 else 0.0)
                            pos_pres.append(float(pres_cpu[bi].item()))
                        elif cname in neg_cats:
                            neg_fp35.append(1.0 if bool((pr_b > 0.35).any().item()) else 0.0)
                            neg_pres.append(float(pres_cpu[bi].item()))

                img_cand.sort(key=lambda z: z[0], reverse=True)
                cand_top100 = img_cand[:100]
                for sc, _, _, cid, bbox in cand_top100:
                    det_ranked.append({"image_id": img_id, "category_id": cid, "bbox": bbox, "score": sc})

                need_by_chunk: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
                for _, p_idx, q_idx, _, _ in cand_top100:
                    need_by_chunk[p_idx // chunk_sz][p_idx % chunk_sz].add(q_idx)

                rle_map: dict[tuple[int, int], dict] = {}
                for ci_idx, (s_off, out_c) in enumerate(chunk_outs):
                    if ci_idx not in need_by_chunk:
                        continue
                    loc_bis = sorted(need_by_chunk[ci_idx].keys())
                    seg_c = model.decode_concept_masks(cfpn, out_c, prompt_indices=loc_bis)["pred_masks"]
                    for li, loc_bi in enumerate(loc_bis):
                        p_idx = s_off + loc_bi
                        qs = sorted(need_by_chunk[ci_idx][loc_bi])
                        q_t = torch.tensor(qs, dtype=torch.long, device=device)
                        mb = unpad_mask_logits(seg_c[li, q_t], nh, nw, h, w, img_size=img_size)
                        for j, qi in enumerate(qs):
                            rle_map[(p_idx, qi)] = _encode_mask_rle(mb[j])

                for sc, p_idx, q_idx, cid, _ in cand_top100:
                    seg_ranked.append({"image_id": img_id, "category_id": cid, "segmentation": rle_map[(p_idx, q_idx)], "score": sc})

                a0 = anns[0]
                sx, sy = float(nw) / max(1, w), float(nh) / max(1, h)
                gx, gy, gw, gh = a0["bbox"]
                ex_box = torch.tensor(
                    [[[(gx + 0.5 * gw) * sx / s_f, (gy + 0.5 * gh) * sy / s_f, max(1e-3, gw * sx / s_f), max(1e-3, gh * sy / s_f)]]],
                    device=device,
                )
                oe, _ = model.forward_grounding(
                    [cfpn[-1]], vf, vm, valid_hw56=hw56, boxes_cxcywh=ex_box, box_labels=torch.ones((1, 1), dtype=torch.long, device=device)
                )
                _, _, pe_all, bxe_all = unpack_grounding_outputs(oe)
                pe_cpu0, bxe_cpu0 = pe_all[0].cpu(), bxe_all[0].cpu()
                ke = pe_cpu0 > 0.30
                same_gt = [a["bbox"] for a in anns if a["category_id"] == a0["category_id"]]
                b_ex = boxes_lb_to_orig_xyxy(bxe_cpu0[ke], nh, nw, h, w, img_size=img_size) if ke.any() else np.zeros((0, 4))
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
            rare_imgs = [
                im for im in lvis["images"] if rare_anns[im["id"]] and im.get("coco_url", "").split("/")[-1] not in test_500_files
            ][:80]

            def _prep_rare(im: dict):
                fname = im.get("coco_url", "").split("/")[-1]
                try:
                    rgb = reader.read_rgb(f"val2017/{fname}")
                except Exception:
                    return None
                x_s, (nh, nw), (h, w) = preprocess_letterbox(rgb, img_size=img_size)
                return im["id"], x_s, (nh, nw), (h, w)

            r_ious, r_hit50, r_pres = [], [], []
            for prep in _prefetch_iter(rare_imgs, _prep_rare, max_workers=4, prefetch=8):
                if prep is None:
                    continue
                im_id, x_s, (nh, nw), (h, w) = prep
                x_dev = x_s.unsqueeze(0).to(device)
                hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]
                with torch.inference_mode(), _autocast(device, amp_dtype):
                    cfpn = model.encode_vision_concept(x_dev)
                    cids = list(rare_anns[im_id].keys())[:2]
                    names = [cat_lvis[c]["name"].replace("_", " ") for c in cids]
                    lf, lm = model.text_encoder.forward_tokens(tokenizer(names, context_length=32).to(device))
                    out, _ = model.forward_grounding([cfpn[-1]], lf, lm, valid_hw56=hw56)
                    pres, _, probs, bx = unpack_grounding_outputs(out)
                    pres_cpu, probs_cpu, bx_cpu = pres.cpu(), probs.cpu(), bx.cpu()
                    for bi, cid in enumerate(cids):
                        k = probs_cpu[bi] > 0.25
                        b_k = boxes_lb_to_orig_xyxy(bx_cpu[bi, k], nh, nw, h, w, img_size=img_size) if k.any() else np.zeros((0, 4))
                        iou = float(boxes_xyxy_to_gt_ious(b_k, rare_anns[im_id][cid]).max()) if len(b_k) > 0 else 0.0
                        r_ious.append(iou)
                        r_hit50.append(1.0 if iou >= 0.5 else 0.0)
                        r_pres.append(float(pres_cpu[bi].item()))
            lvis_dev = {
                "n": len(r_ious),
                "rare_mIoU": round(float(np.mean(r_ious)) * 100.0, 2) if r_ious else 0.0,
                "rare_recall50": round(float(np.mean(r_hit50)) * 100.0, 2) if r_hit50 else 0.0,
                "rare_pres": round(float(np.mean(r_pres)), 3) if r_pres else 0.0,
            }

        saco_dev = {}
        if (saco_dir / "annotations" / "sa1b_dev_a.json").exists():
            saco_dev = eval_saco_split(
                model,
                tokenizer,
                saco_dir,
                "sa1b_dev",
                "sa1b",
                device,
                amp_dtype,
                eval_thresholds=(0.30, 0.35, 0.40, 0.45, 0.50),
                prompt_chunk=chunk_sz,
            )

        int_probe = eval_interactive_coco(model, coco_gt, reader, dev_ids, device, amp_dtype, max_instances=100)
        int_lvis = (
            eval_interactive_lvis(model, data_dir, reader, device, amp_dtype, max_instances=None)
            if (eval_lvis_interactive and lvis_path.exists())
            else None
        )
        lat = bench_latency(model, tokenizer, device, amp_dtype, runs=15)
        meta = build_eval_metadata(model)
    finally:
        if hasattr(reader, "close"):
            reader.close()

    out_dev: dict[str, Any] = {
        "backbone": model.backbone_name,
        "neck_variant": getattr(model, "neck_variant", "dual"),
        "img_size": model.img_size,
        "detr_layers": meta["detr_layers"],
        "text_encoder": meta["text_encoder"],
        "pixel_decoder_stages": meta["pixel_decoder_stages"],
        "params_M": getattr(model, "_unfused_params_M", round(sum(p.numel() for p in model.parameters()) / 1e6, 2)),
        "coco_dev_100": {
            "pos_mIoU": round(float(np.mean(pos_ious)) * 100.0, 2) if pos_ious else 0.0,
            "pos_recall50": round(float(np.mean(pos_hit50)) * 100.0, 2) if pos_hit50 else 0.0,
            "pos_pres": round(float(np.mean(pos_pres)), 3) if pos_pres else 0.0,
            "neg_fp_rate35": round(float(np.mean(neg_fp35)) * 100.0, 2) if neg_fp35 else 0.0,
            "neg_pres": round(float(np.mean(neg_pres)), 3) if neg_pres else 0.0,
            "ranked_det_AP": run_coco_eval(coco_gt, det_ranked, "bbox", dev_ids),
            "ranked_seg_AP": run_coco_eval(coco_gt, seg_ranked, "segm", dev_ids),
            "exemplar_box_mIoU": round(float(np.mean(ex_ious)) * 100.0, 2) if ex_ious else 0.0,
        },
        "lvis_rare_dev": lvis_dev,
        "saco_sa1b_dev": saco_dev,
        "interactive_probe_dev": int_probe,
        "latency": lat,
    }
    if int_lvis is not None:
        out_dev["interactive_lvis"] = int_lvis
    return out_dev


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
    eval_lvis_interactive: bool = True,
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
        "pixel_decoder_stages": meta["pixel_decoder_stages"],
        "dynamic_multimask_via_stability": bool(getattr(model.mask_decoder, "dynamic_multimask_via_stability", False)),
        "prompt_chunk": chunk_sz,
        "num_coco_imgs": len(img_ids_500),
        "num_interactive_imgs": len(img_ids_int),
        "params_M": getattr(model, "_unfused_params_M", round(sum(p.numel() for p in model.parameters()) / 1e6, 2)),
    }

    try:
        results["interactive_coco"] = eval_interactive_coco(
            model, coco_gt, reader, img_ids_int, device, amp_dtype, max_instances=None
        )
        print("Interactive COCO:", results["interactive_coco"], flush=True)

        results["hqseg"] = eval_hqseg(model, data_dir, device, amp_dtype)
        print("HQSeg:", results["hqseg"], flush=True)

        if eval_lvis_interactive and (data_dir / "datasets" / "annotations" / "lvis_v1_val.json").exists():
            results["interactive_lvis"] = eval_interactive_lvis(
                model, data_dir, reader, device, amp_dtype, max_instances=None
            )
            print("Interactive LVIS:", results["interactive_lvis"], flush=True)

        results["coco_concept"] = eval_coco_concept(
            model, coco_gt, reader, img_ids_500, tokenizer, device, amp_dtype, prompt_chunk=chunk_sz
        )
        print("COCO Concept & Exemplar:", results["coco_concept"], flush=True)

        results["lvis_v1_val2017_300img"] = eval_lvis_subset(
            model, data_dir, reader, tokenizer, device, amp_dtype, prompt_chunk=chunk_sz
        )
        print("LVIS 300-img:", results["lvis_v1_val2017_300img"], flush=True)
    finally:
        if hasattr(reader, "close"):
            reader.close()

    results["refcoco_val_500refs"] = eval_refcoco(
        model, data_dir, tokenizer, device, amp_dtype, prompt_chunk=chunk_sz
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
                model,
                tokenizer,
                saco_dir,
                "sa1b_dev",
                "sa1b",
                device,
                amp_dtype,
                score_cutoff=0.25,
                eval_thresholds=dev_thrs,
                prompt_chunk=chunk_sz,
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
                    model,
                    tokenizer,
                    saco_dir,
                    split_name,
                    img_sub,
                    device,
                    amp_dtype,
                    score_cutoff=score_cut,
                    eval_thresholds=eval_thrs,
                    prompt_chunk=chunk_sz,
                )
                print(f"SA-Co {split_name}:", saco_out[split_name], flush=True)
        macro_pair = _summarize_saco_macro_avg(saco_out, tau_star)
        if macro_pair is not None:
            saco_out["Macro_Avg_t0.50"], saco_out["Macro_Avg_calibrated"] = macro_pair
            print(
                f"SA-Co Macro_Avg (t=0.50 / tau*={tau_star:.2f}):",
                saco_out["Macro_Avg_t0.50"],
                saco_out["Macro_Avg_calibrated"],
                flush=True,
            )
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
    parser.add_argument("--prompt_chunk", type=int, default=None, help="Prompts per DETR forward (default: 40 on CUDA, 16 on MPS/CPU)")
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--saco_out_json", type=str, default="")
    parser.add_argument("--num_coco_imgs", type=int, default=500)
    parser.add_argument("--num_interactive_imgs", type=int, default=1000)
    parser.add_argument(
        "--eval_lvis_interactive",
        dest="eval_lvis_interactive",
        action="store_true",
        default=None,
        help="Evaluate LVIS v1 Interactive (300-img, 4,398-instance split; enabled by default in --mode full when lvis_v1_val.json exists)",
    )
    parser.add_argument(
        "--no_eval_lvis_interactive",
        dest="eval_lvis_interactive",
        action="store_false",
        help="Skip LVIS v1 Interactive benchmark in --mode full",
    )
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
    model._unfused_params_M = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)  # type: ignore[attr-defined]
    fuse_eval_conv_bn(model)
    if args.override_padding_mask != "auto":
        model.use_padding_mask = args.override_padding_mask == "on"
    apply_stability_override(model, ck, args.override_stability)

    if args.mode == "dev":
        entry = run_dev_eval(
            model,
            tokenizer,
            data_dir,
            Path(args.saco_dir),
            device,
            amp_dtype,
            prompt_chunk=prompt_chunk,
            eval_lvis_interactive=bool(args.eval_lvis_interactive),
        )
    else:
        run_lvis_int = True if args.eval_lvis_interactive is None else bool(args.eval_lvis_interactive)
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
            eval_lvis_interactive=run_lvis_int,
        )
    entry["ckpt"] = args.ckpt
    entry["detr_layers"] = f"{model.num_enc_layers}E/{model.num_dec_layers}D"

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
