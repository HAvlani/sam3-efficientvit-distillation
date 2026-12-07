"""High-level 5-mode inference predictor for EfficientViT-SAM3."""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from model import (
    SAM3StudentModel, boxes_lb_to_orig_xyxy, build_sam3_tokenizer, collate_text_cache,
    load_student_model, preprocess_letterbox, unpack_grounding_outputs, unpad_mask_logits,
)
from portability import AUTO_REPOS_DIR, cuda_supports_hw_bf16

DEFAULT_RELEASE_CKPT_NAME = "efficientvit_sam3_136m.pt"
DEFAULT_HF_REPO = os.environ.get("EFFICIENTVIT_SAM3_HF_REPO", "havlani/efficientvit-sam3")


def fuse_eval_conv_bn(module: nn.Module) -> int:
    try:
        from efficientvit.models.nn.ops import ConvLayer
    except ImportError:
        return 0
    n = 0
    for sub in module.modules():
        if isinstance(sub, ConvLayer) and isinstance(getattr(sub, "conv", None), nn.Conv2d) and isinstance(getattr(sub, "norm", None), nn.BatchNorm2d):
            sub.conv, sub.norm, n = torch.nn.utils.fuse_conv_bn_eval(sub.conv.eval(), sub.norm.eval()), None, n + 1
    return n


def _to_mps_optimal_dtypes(module: nn.Module) -> nn.Module:
    module.half()
    for sub in module.modules():
        if isinstance(sub, (nn.LayerNorm, nn.GroupNorm, nn.modules.batchnorm._BatchNorm)):
            sub.float()
    return module


class SAM3StudentPredictor:
    """5-mode predictor for `SAM3StudentModel` on CUDA / MPS / CPU."""

    def __init__(self, model: SAM3StudentModel, tokenizer: Any, device: str):
        self._device, self.device = torch.device(device), str(device)
        is_cuda, is_mps = self._device.type == "cuda", self._device.type == "mps"
        model = model.eval()
        fuse_eval_conv_bn(model)
        if is_mps:
            _to_mps_optimal_dtypes(model)
        elif not is_cuda:
            model = model.float()
        self.model, self.tokenizer = model.to(self._device).eval(), tokenizer
        self._amp_dtype = torch.bfloat16 if (is_cuda and cuda_supports_hw_bf16()) else (torch.float16 if (is_cuda or is_mps) else torch.float32)
        self._state: dict[str, Any] = {}
        self._text_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._x_buf: torch.Tensor | None = None

    def _autocast(self):
        return torch.autocast(device_type=self._device.type, dtype=self._amp_dtype, enabled=True) if self._device.type in ("cuda", "mps") else contextlib.nullcontext()

    def _require_image(self) -> None:
        if not self._state:
            raise RuntimeError("Call set_image(rgb) before calling predict_*().")

    def clear_text_cache(self, include_visual: bool = False) -> None:
        self._text_cache.clear()
        if include_visual:
            self.model._visual_text_cache = None

    def set_resolution(self, img_size: int) -> None:
        s = int(img_size)
        if s <= 0 or (s % 16) != 0:
            raise ValueError(f"img_size must be a positive multiple of 16, got {img_size}")
        g = s // 16
        self.model.img_size, self.model.grid_size = s, g
        pe = self.model.prompt_encoder
        pe.image_embedding_size, pe.input_image_size, pe.mask_input_size = (g, g), (s, s), (4 * g, 4 * g)
        self._state.clear()
        self._x_buf = None

    @classmethod
    def from_pretrained(
        cls, ckpt_path: str | Path = Path("checkpoints") / DEFAULT_RELEASE_CKPT_NAME,
        repos_dir: str | Path = AUTO_REPOS_DIR, device: str | None = None,
        auto_download: bool = True, img_size: int | None = None,
    ) -> "SAM3StudentPredictor":
        ckpt_p = Path(ckpt_path)
        if not ckpt_p.exists() and auto_download and ckpt_p.name == DEFAULT_RELEASE_CKPT_NAME:
            from huggingface_hub import hf_hub_download

            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            print(f"[EfficientViT-SAM3] Downloading {DEFAULT_RELEASE_CKPT_NAME} from {DEFAULT_HF_REPO} ...", flush=True)
            ckpt_p = Path(hf_hub_download(repo_id=DEFAULT_HF_REPO, filename=DEFAULT_RELEASE_CKPT_NAME, local_dir=str(ckpt_p.parent)))
        device = device or ("cuda" if torch.cuda.is_available() else ("mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"))
        model, _ = load_student_model(ckpt_p, repos_dir=repos_dir, device=("cpu" if str(device) == "mps" else device), eval_mode=True)
        inst = cls(model=model, tokenizer=build_sam3_tokenizer(repos_dir), device=device)
        if img_size is not None and int(img_size) != int(inst.model.img_size):
            inst.set_resolution(int(img_size))
        return inst

    @torch.inference_mode()
    def _encode_tokens(self, phrases: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        normed = [p.strip() for p in phrases]
        if normed == ["visual"]:
            return self.model.encode_visual_prompt(self.tokenizer)
        missing = [p for p in dict.fromkeys(normed) if p not in self._text_cache]
        if missing:
            if len(self._text_cache) > 2048:
                self._text_cache.clear()
            with self._autocast():
                lf_m, lm_m = self.model.text_encoder.forward_tokens(self.tokenizer(missing, context_length=32).to(self.device))
            for i, p in enumerate(missing):
                self._text_cache[p] = (lf_m[:, i : i + 1], lm_m[i : i + 1])
        return collate_text_cache([self._text_cache[p] for p in normed])

    @torch.inference_mode()
    def set_image(self, rgb: np.ndarray) -> None:
        s = self.model.img_size
        x, (nh, nw), orig_hw = preprocess_letterbox(rgb, img_size=s)
        if self._device.type == "mps":
            if self._x_buf is None or self._x_buf.shape[-2:] != (s, s) or self._x_buf.device != self._device:
                self._x_buf = torch.empty((1, 3, s, s), dtype=torch.float32, device=self._device)
            self._x_buf.copy_(x.unsqueeze(0))
            x_in = self._x_buf
        else:
            x_in = x.unsqueeze(0).to(self.device)
        with self._autocast():
            bb = self.model.trunk(x_in)
            p2_mid, fpn2 = self.model.neck.encode_p2(bb)
        self._state = {
            "bb": bb, "p2_mid": p2_mid, "fpn2": fpn2, "concept_fpn": None, "interactive_feats": None,
            "dummy_geo": None, "lb_hw": (nh, nw), "hw56": [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))], "orig_hw": orig_hw,
        }

    @torch.inference_mode()
    def _get_interactive_feats(self):
        if self._state["interactive_feats"] is None:
            with self._autocast():
                self._state["interactive_feats"] = self.model.neck.encode_interactive(self._state["bb"], self._state["p2_mid"], self._state["fpn2"])
        return self._state["interactive_feats"]

    @torch.inference_mode()
    def _get_concept_fpn(self):
        if self._state["concept_fpn"] is None:
            with self._autocast():
                self._state["concept_fpn"] = self.model.neck.encode_concept(self._state["bb"], self._state["p2_mid"], self._state["fpn2"])
        return self._state["concept_fpn"]

    @torch.inference_mode()
    def predict_points(
        self, point_coords: np.ndarray, point_labels: np.ndarray, mask_input: torch.Tensor | None = None,
        multimask_output: bool = True, return_all_masks: bool = False, return_logits_only: bool = False,
    ) -> tuple[Any, ...]:
        self._require_image()
        (nh, nw), (oh, ow) = self._state["lb_hw"], self._state["orig_hw"]
        pts = np.asarray(point_coords, dtype=np.float32).reshape(-1, 2).copy()
        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(ow)) * (float(nw) / max(1, ow))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(oh)) * (float(nh) / max(1, oh))
        pt_t = torch.from_numpy(pts).unsqueeze(0).to(self.device)
        lb_t = torch.as_tensor(np.asarray(point_labels, dtype=np.int64).reshape(-1), dtype=torch.int64, device=self.device).unsqueeze(0)
        if mask_input is not None:
            mask_input = torch.as_tensor(mask_input, dtype=torch.float32, device=self.device)
            mask_input = (mask_input[None, None] if mask_input.ndim == 2 else (mask_input.unsqueeze(1) if mask_input.ndim == 3 else mask_input)).clamp(-32.0, 32.0)
        emb2, hr_feats = self._get_interactive_feats()
        with self._autocast():
            m, iou = self.model.decode_interactive(emb2, hr_feats, points=(pt_t, lb_t), mask_input=mask_input, multimask_output=multimask_output)
        best = int(iou[0].argmax().item()) if multimask_output else 0
        lr = m[:, best : best + 1].clamp(-32.0, 32.0)
        if return_all_masks:
            return unpad_mask_logits(m[0], nh, nw, oh, ow, self.model.img_size), iou[0].float().cpu().numpy(), best, lr
        if return_logits_only:
            return None, float(iou[0, best].item()), lr
        return unpad_mask_logits(m[0, best : best + 1], nh, nw, oh, ow, self.model.img_size)[0], float(iou[0, best].item()), lr

    @torch.inference_mode()
    def predict_box(self, box_xyxy: np.ndarray, multimask_output: bool = False) -> tuple[np.ndarray, float]:
        self._require_image()
        (nh, nw), (oh, ow) = self._state["lb_hw"], self._state["orig_hw"]
        x1, y1, x2, y2 = [float(v) for v in np.asarray(box_xyxy, dtype=np.float32).reshape(4)]
        b = np.array([
            max(0.0, min(float(ow), min(x1, x2))) * nw / max(1, ow), max(0.0, min(float(oh), min(y1, y2))) * nh / max(1, oh),
            max(0.0, min(float(ow), max(x1, x2))) * nw / max(1, ow), max(0.0, min(float(oh), max(y1, y2))) * nh / max(1, oh),
        ], dtype=np.float32)
        emb2, hr_feats = self._get_interactive_feats()
        with self._autocast():
            m, iou = self.model.decode_interactive(emb2, hr_feats, boxes=torch.from_numpy(b).unsqueeze(0).to(self.device), multimask_output=multimask_output)
        best = int(iou[0].argmax().item()) if multimask_output else 0
        return unpad_mask_logits(m[0, best : best + 1], nh, nw, oh, ow, self.model.img_size)[0], float(iou[0, best].item())

    def _decode_grounding(self, out: dict[str, Any], threshold: float, max_inst: int = 50) -> list[dict[str, Any]]:
        pres, _, probs, boxes_n = unpack_grounding_outputs(out)
        (nh, nw), (oh, ow) = self._state["lb_hw"], self._state["orig_hw"]
        k_by_bi = {
            bi: k[torch.argsort(probs[bi, k], descending=True)[:max_inst]]
            for bi in range(probs.shape[0])
            if (k := torch.nonzero(probs[bi] > threshold, as_tuple=False).squeeze(-1)).numel() > 0
        }
        seg_by_bi: dict[int, torch.Tensor] = {}
        if k_by_bi:
            pos_p = list(k_by_bi)
            with self._autocast():
                seg_out = self.model.decode_concept_masks(self._get_concept_fpn(), out, prompt_indices=pos_p, query_indices=[k_by_bi[bi] for bi in pos_p])
            seg_by_bi = dict(zip(pos_p, seg_out["pred_masks_list"]))
        results = []
        for bi in range(probs.shape[0]):
            if bi not in seg_by_bi:
                results.append({"present": False, "presence_score": float(pres[bi].item()), "masks": np.zeros((0, oh, ow), bool), "union_mask": np.zeros((oh, ow), bool), "boxes": np.zeros((0, 4), np.float32), "scores": np.zeros((0,), np.float32)})
            else:
                k_idx = k_by_bi[bi]
                ms = unpad_mask_logits(seg_by_bi[bi], nh, nw, oh, ow, self.model.img_size)
                results.append({"present": True, "presence_score": float(pres[bi].item()), "masks": ms, "union_mask": ms.any(axis=0), "boxes": boxes_lb_to_orig_xyxy(boxes_n[bi, k_idx], nh, nw, oh, ow, self.model.img_size), "scores": probs[bi, k_idx].float().cpu().numpy()})
        return results

    @torch.inference_mode()
    def predict_text(self, phrases: list[str], threshold: float = 0.35, max_inst: int = 50, chunk_size: int | None = None) -> dict[str, dict[str, Any]]:
        self._require_image()
        results: dict[str, dict[str, Any]] = {}
        step = max(1, int((40 if self._device.type == "cuda" else 16) if chunk_size is None else chunk_size))
        for s in range(0, len(phrases), step):
            chunk = phrases[s : s + step]
            lf, lm = self._encode_tokens(chunk)
            with self._autocast():
                out, _ = self.model.forward_grounding([self._state["fpn2"]], lf, lm, valid_hw56=self._state["hw56"], cached_dummy_geo=self._state.get("dummy_geo"))
            if self._state.get("dummy_geo") is None and "_dummy_geo" in out:
                self._state["dummy_geo"] = out["_dummy_geo"]
            for phrase, res in zip(chunk, self._decode_grounding(out, threshold, max_inst)):
                results[phrase] = res
        return results

    @torch.inference_mode()
    def predict_exemplar(self, seed_box_xyxy: np.ndarray, threshold: float = 0.35, max_inst: int = 50) -> dict[str, Any]:
        self._require_image()
        (nh, nw), (oh, ow), s = self._state["lb_hw"], self._state["orig_hw"], float(self.model.img_size)
        x1, y1, x2, y2 = [float(v) for v in np.asarray(seed_box_xyxy, dtype=np.float32).reshape(4)]
        x1n, x2n = sorted(max(0.0, min(1.0, (v * nw / max(1, ow)) / s)) for v in (x1, x2))
        y1n, y2n = sorted(max(0.0, min(1.0, (v * nh / max(1, oh)) / s)) for v in (y1, y2))
        box_c = torch.tensor([[[0.5 * (x1n + x2n), 0.5 * (y1n + y2n), max(1e-4, x2n - x1n), max(1e-4, y2n - y1n)]]], device=self.device)
        with self._autocast():
            lf, lm = self.model.encode_visual_prompt(self.tokenizer)
            out, _ = self.model.forward_grounding([self._state["fpn2"]], lf, lm, valid_hw56=self._state["hw56"], boxes_cxcywh=box_c, box_labels=torch.ones((1, 1), dtype=torch.long, device=self.device))
        return self._decode_grounding(out, threshold, max_inst)[0]

    @torch.inference_mode()
    def predict_click_find_all(self, click_xy: tuple[float, float] | np.ndarray, point_labels: np.ndarray | None = None, threshold: float = 0.35, max_inst: int = 50) -> dict[str, Any]:
        self._require_image()
        pts = np.asarray(click_xy, dtype=np.float32).reshape(-1, 2)
        lbls = np.ones((len(pts),), dtype=np.int64) if point_labels is None else np.asarray(point_labels, dtype=np.int64).reshape(-1)
        seed_mask, seed_iou, _ = self.predict_points(pts, lbls, multimask_output=(len(pts) == 1))
        oh, ow = self._state["orig_hw"]
        ys, xs = np.where(seed_mask)
        seed_box = np.array([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())], np.float32) if len(xs) else np.array([max(0.0, pts[0, 0] - 8.0), max(0.0, pts[0, 1] - 8.0), min(float(ow), pts[0, 0] + 8.0), min(float(oh), pts[0, 1] + 8.0)], np.float32)
        ex_out = self.predict_exemplar(seed_box, threshold, max_inst)
        ex_out.update(seed_mask=seed_mask, seed_box=seed_box, seed_iou=float(seed_iou), union_mask=np.logical_or(ex_out["union_mask"], seed_mask))
        if bool(seed_mask.any()):
            ex_out["present"] = True
        return ex_out
