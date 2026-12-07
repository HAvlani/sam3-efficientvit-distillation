"""High-level 5-mode inference predictor for EfficientViT-SAM3 (clicks, boxes, text, exemplar, find-all)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from portability import AUTO_REPOS_DIR, _patch_sam3_device_portability, ensure_repo_paths
from model import (
    SAM3StudentModel,
    boxes_lb_to_orig_xyxy,
    build_sam3_tokenizer,
    collate_text_cache,
    load_student_model,
    preprocess_letterbox,
    unpack_grounding_outputs,
    unpad_mask_logits,
)

DEFAULT_RELEASE_CKPT_NAME = "efficientvit_sam3_136m.pt"
DEFAULT_HF_REPO = os.environ.get("EFFICIENTVIT_SAM3_HF_REPO", "havlani/efficientvit-sam3")


def fuse_eval_conv_bn(module: nn.Module) -> int:
    """Algebraically fuse eval-mode `ConvLayer` (`Conv2d + BatchNorm2d`) pairs for zero-overhead inference."""
    try:
        from efficientvit.models.nn.ops import ConvLayer
    except ImportError:
        return 0
    n_fused = 0
    for sub in module.modules():
        if (
            isinstance(sub, ConvLayer)
            and isinstance(getattr(sub, "conv", None), nn.Conv2d)
            and isinstance(getattr(sub, "norm", None), nn.BatchNorm2d)
        ):
            sub.conv = torch.nn.utils.fuse_conv_bn_eval(sub.conv.eval(), sub.norm.eval())
            sub.norm = None
            n_fused += 1
    return n_fused


def _to_mps_optimal_dtypes(module: nn.Module) -> nn.Module:
    """Store Conv/Linear/Embedding weights in FP16 (3x lower MPS RAM, 0 autocast cache duplication) while keeping Norms FP32."""
    module.half()
    for sub in module.modules():
        if isinstance(sub, (nn.LayerNorm, nn.GroupNorm, nn.modules.batchnorm._BatchNorm)):
            sub.float()
    return module


class SAM3StudentPredictor:
    """5-mode research predictor for `SAM3StudentModel` on CUDA / MPS / CPU."""

    def __init__(self, model: SAM3StudentModel, tokenizer: Any, device: str):
        self._device = torch.device(device)
        self.device = str(device)
        is_cuda = self._device.type == "cuda"
        is_mps = self._device.type == "mps"
        model = model.eval()
        fuse_eval_conv_bn(model)
        if is_mps:
            _to_mps_optimal_dtypes(model)
        elif not is_cuda:
            model = model.float()
        self.model = model.to(self._device).eval()
        self.tokenizer = tokenizer
        self._amp_dtype = (
            torch.bfloat16
            if (is_cuda and cuda_supports_hw_bf16())
            else (torch.float16 if (is_cuda or is_mps) else torch.float32)
        )
        self._state: dict[str, Any] = {}
        self._text_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._x_buf: torch.Tensor | None = None

    def _autocast(self):
        if self._device.type in ("cuda", "mps"):
            return torch.autocast(device_type=self._device.type, dtype=self._amp_dtype, enabled=True)
        return contextlib.nullcontext()

    def _require_image(self) -> None:
        if not self._state:
            raise RuntimeError("Call set_image(rgb) before calling predict_*().")

    def clear_text_cache(self, include_visual: bool = False) -> None:
        self._text_cache.clear()
        if include_visual:
            self.model._visual_text_cache = None

    def set_resolution(self, img_size: int) -> None:
        """Dynamically switch inference resolution (e.g. `896` for max speed or `1024` for high-res)."""
        s = int(img_size)
        if s <= 0 or (s % 16) != 0:
            raise ValueError(f"img_size must be a positive multiple of 16, got {img_size}")
        g = s // 16
        self.model.img_size = s
        self.model.grid_size = g
        pe = self.model.prompt_encoder
        pe.image_embedding_size = (g, g)
        pe.input_image_size = (s, s)
        pe.mask_input_size = (4 * g, 4 * g)
        self._state.clear()
        self._x_buf = None

    @classmethod
    def from_pretrained(
        cls,
        ckpt_path: str | Path = Path("checkpoints") / DEFAULT_RELEASE_CKPT_NAME,
        repos_dir: str | Path = AUTO_REPOS_DIR,
        device: str | None = None,
        auto_download: bool = True,
        img_size: int | None = None,
    ) -> "SAM3StudentPredictor":
        ckpt_p = Path(ckpt_path)
        if not ckpt_p.exists() and auto_download and ckpt_p.name == DEFAULT_RELEASE_CKPT_NAME:
            from huggingface_hub import hf_hub_download

            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            print(f"[EfficientViT-SAM3] Downloading {DEFAULT_RELEASE_CKPT_NAME} from {DEFAULT_HF_REPO} ...", flush=True)
            ckpt_p = Path(hf_hub_download(repo_id=DEFAULT_HF_REPO, filename=DEFAULT_RELEASE_CKPT_NAME, local_dir=str(ckpt_p.parent)))
        if device is None:
            device = "cuda" if torch.cuda.is_available() else ("mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu")
        load_dev = "cpu" if str(device) == "mps" else device
        model, _ = load_student_model(ckpt_p, repos_dir=repos_dir, device=load_dev, eval_mode=True)
        inst = cls(model=model, tokenizer=build_sam3_tokenizer(repos_dir), device=device)
        if img_size is not None and int(img_size) != int(inst.model.img_size):
            inst.set_resolution(int(img_size))
        return inst

    @torch.inference_mode()
    def _encode_tokens(self, phrases: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        normed = [p.strip() for p in phrases]
        if len(normed) == 1 and normed[0] == "visual":
            return self.model.encode_visual_prompt(self.tokenizer)
        missing = [p for p in dict.fromkeys(normed) if p not in self._text_cache]
        if missing:
            if len(self._text_cache) > 2048:
                self._text_cache.clear()
            tok_t = self.tokenizer(missing, context_length=32).to(self.device)
            with self._autocast():
                lf_m, lm_m = self.model.text_encoder.forward_tokens(tok_t)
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
        hw56 = [(max(1, round(nh / 16.0)), max(1, round(nw / 16.0)))]
        with self._autocast():
            bb = self.model.trunk(x_in)
            p2_mid, fpn2 = self.model.neck.encode_p2(bb)
        self._state = {
            "bb": bb,
            "p2_mid": p2_mid,
            "fpn2": fpn2,
            "shared_hr": None,
            "concept_fpn": None,
            "interactive_feats": None,
            "dummy_geo": None,
            "lb_hw": (nh, nw),
            "hw56": hw56,
            "orig_hw": orig_hw,
        }

    @torch.inference_mode()
    def _get_shared_hr(self, need_p0: bool = True) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        if self.model.neck.shares_highres:
            cur = self._state["shared_hr"]
            if cur is None or (need_p0 and cur[1] is None):
                with self._autocast():
                    self._state["shared_hr"] = self.model.neck.encode_shared_highres(
                        self._state["bb"], self._state["p2_mid"], need_p0=need_p0
                    )
        return self._state["shared_hr"]

    @torch.inference_mode()
    def _get_interactive_feats(self) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if self._state["interactive_feats"] is None:
            hr = self._get_shared_hr(need_p0=True)
            with self._autocast():
                self._state["interactive_feats"] = self.model.neck.encode_interactive(
                    self._state["bb"], self._state["p2_mid"], self._state["fpn2"], shared_hr=hr
                )
        return self._state["interactive_feats"]

    @torch.inference_mode()
    def _get_concept_fpn(self) -> list[torch.Tensor]:
        if self._state["concept_fpn"] is None:
            need_p0 = self.model.pixel_decoder_stages > 1
            hr = self._get_shared_hr(need_p0=need_p0)
            with self._autocast():
                self._state["concept_fpn"] = self.model.neck.encode_concept(
                    self._state["bb"], self._state["p2_mid"], self._state["fpn2"], shared_hr=hr, need_p0=need_p0
                )
        return self._state["concept_fpn"]

    @torch.inference_mode()
    def predict_points(
        self,
        point_coords: np.ndarray,
        point_labels: np.ndarray,
        mask_input: torch.Tensor | None = None,
        multimask_output: bool = True,
        return_all_masks: bool = False,
        return_logits_only: bool = False,
    ) -> tuple[Any, ...]:
        self._require_image()
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        pts = np.asarray(point_coords, dtype=np.float32).reshape(-1, 2).copy()
        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(ow)) * (float(nw) / max(1, ow))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(oh)) * (float(nh) / max(1, oh))
        pt_t = torch.from_numpy(pts).unsqueeze(0).to(self.device)
        lb_t = torch.as_tensor(np.asarray(point_labels, dtype=np.int64).reshape(-1), dtype=torch.int64, device=self.device).unsqueeze(0)
        if mask_input is not None:
            mask_input = torch.as_tensor(mask_input, dtype=torch.float32, device=self.device)
            if mask_input.ndim == 2:
                mask_input = mask_input[None, None]
            elif mask_input.ndim == 3:
                mask_input = mask_input.unsqueeze(1)
            mask_input = mask_input.clamp(-32.0, 32.0)
        emb2, hr_feats = self._get_interactive_feats()
        with self._autocast():
            m, iou = self.model.decode_interactive(
                emb2, hr_feats, points=(pt_t, lb_t), mask_input=mask_input, multimask_output=multimask_output
            )
        best = int(iou[0].argmax().item()) if multimask_output else 0
        low_res_best = m[:, best : best + 1].clamp(-32.0, 32.0)
        if return_all_masks:
            all_masks = unpad_mask_logits(m[0], nh, nw, oh, ow, img_size=self.model.img_size)
            all_ious = iou[0].float().cpu().numpy()
            return all_masks, all_ious, best, low_res_best
        if return_logits_only:
            return None, float(iou[0, best].item()), low_res_best
        mask_np = unpad_mask_logits(m[0, best : best + 1], nh, nw, oh, ow, img_size=self.model.img_size)[0]
        return mask_np, float(iou[0, best].item()), low_res_best

    @torch.inference_mode()
    def predict_box(self, box_xyxy: np.ndarray, multimask_output: bool = False) -> tuple[np.ndarray, float]:
        self._require_image()
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        x1, y1, x2, y2 = [float(v) for v in np.asarray(box_xyxy, dtype=np.float32).reshape(4)]
        x1, x2 = max(0.0, min(float(ow), min(x1, x2))), max(0.0, min(float(ow), max(x1, x2)))
        y1, y2 = max(0.0, min(float(oh), min(y1, y2))), max(0.0, min(float(oh), max(y1, y2)))
        b = np.array([x1, y1, x2, y2], dtype=np.float32)
        b[[0, 2]] *= float(nw) / max(1, ow)
        b[[1, 3]] *= float(nh) / max(1, oh)
        emb2, hr_feats = self._get_interactive_feats()
        with self._autocast():
            m, iou = self.model.decode_interactive(
                emb2, hr_feats, boxes=torch.from_numpy(b).unsqueeze(0).to(self.device), multimask_output=multimask_output
            )
        best = int(iou[0].argmax().item()) if multimask_output else 0
        mask_np = unpad_mask_logits(m[0, best : best + 1], nh, nw, oh, ow, img_size=self.model.img_size)[0]
        return mask_np, float(iou[0, best].item())

    def _decode_grounding(
        self,
        out: dict[str, Any],
        threshold: float,
        max_inst: int = 50,
    ) -> list[dict[str, Any]]:
        pres, _, probs, boxes_n = unpack_grounding_outputs(out)
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        pos_p: list[int] = []
        k_idx_by_bi: dict[int, torch.Tensor] = {}
        for bi in range(probs.shape[0]):
            k_raw = torch.nonzero(probs[bi] > threshold, as_tuple=False).squeeze(-1)
            if k_raw.numel() > 0:
                pos_p.append(bi)
                k_idx_by_bi[bi] = k_raw[torch.argsort(probs[bi, k_raw], descending=True)[:max_inst]]
        seg_by_bi: dict[int, torch.Tensor] = {}
        if pos_p:
            cfpn = self._get_concept_fpn()
            with self._autocast():
                seg_out = self.model.decode_concept_masks(
                    cfpn, out, prompt_indices=pos_p, query_indices=[k_idx_by_bi[bi] for bi in pos_p]
                )
            for local_i, bi in enumerate(pos_p):
                seg_by_bi[bi] = seg_out["pred_masks_list"][local_i]

        results = []
        for bi in range(probs.shape[0]):
            if bi not in seg_by_bi:
                results.append({
                    "present": False,
                    "presence_score": float(pres[bi].item()),
                    "masks": np.zeros((0, oh, ow), dtype=bool),
                    "union_mask": np.zeros((oh, ow), dtype=bool),
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "scores": np.zeros((0,), dtype=np.float32),
                })
                continue
            k_idx = k_idx_by_bi[bi]
            masks_np = unpad_mask_logits(seg_by_bi[bi], nh, nw, oh, ow, img_size=self.model.img_size)
            results.append({
                "present": True,
                "presence_score": float(pres[bi].item()),
                "masks": masks_np,
                "union_mask": masks_np.any(axis=0),
                "boxes": boxes_lb_to_orig_xyxy(boxes_n[bi, k_idx], nh, nw, oh, ow, img_size=self.model.img_size),
                "scores": probs[bi, k_idx].float().cpu().numpy(),
            })
        return results

    @torch.inference_mode()
    def predict_text(
        self,
        phrases: list[str],
        threshold: float = 0.35,
        max_inst: int = 50,
        chunk_size: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        self._require_image()
        if not phrases:
            return {}
        results: dict[str, dict[str, Any]] = {}
        default_chunk = 40 if self._device.type == "cuda" else 16
        step = max(1, int(default_chunk if chunk_size is None else chunk_size))
        for s in range(0, len(phrases), step):
            chunk = phrases[s : s + step]
            lf, lm = self._encode_tokens(chunk)
            with self._autocast():
                out, _ = self.model.forward_grounding(
                    [self._state["fpn2"]], lf, lm,
                    valid_hw56=self._state["hw56"],
                    cached_dummy_geo=self._state.get("dummy_geo"),
                )
            if self._state.get("dummy_geo") is None and "_dummy_geo" in out:
                self._state["dummy_geo"] = out["_dummy_geo"]
            for phrase, res in zip(chunk, self._decode_grounding(out, threshold=threshold, max_inst=max_inst)):
                results[phrase] = res
        return results

    @torch.inference_mode()
    def predict_exemplar(self, seed_box_xyxy: np.ndarray, threshold: float = 0.35, max_inst: int = 50) -> dict[str, Any]:
        self._require_image()
        nh, nw = self._state["lb_hw"]
        oh, ow = self._state["orig_hw"]
        s = float(self.model.img_size)
        x1, y1, x2, y2 = [float(v) for v in np.asarray(seed_box_xyxy, dtype=np.float32).reshape(4)]
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        x1n = max(0.0, min(1.0, (x1 * nw / max(1, ow)) / s))
        x2n = max(0.0, min(1.0, (x2 * nw / max(1, ow)) / s))
        y1n = max(0.0, min(1.0, (y1 * nh / max(1, oh)) / s))
        y2n = max(0.0, min(1.0, (y2 * nh / max(1, oh)) / s))
        box_c = torch.tensor([[[0.5 * (x1n + x2n), 0.5 * (y1n + y2n), max(1e-4, x2n - x1n), max(1e-4, y2n - y1n)]]], device=self.device)
        with self._autocast():
            lf, lm = self.model.encode_visual_prompt(self.tokenizer)
            out, _ = self.model.forward_grounding(
                [self._state["fpn2"]], lf, lm, valid_hw56=self._state["hw56"],
                boxes_cxcywh=box_c, box_labels=torch.ones((1, 1), dtype=torch.long, device=self.device),
            )
        return self._decode_grounding(out, threshold=threshold, max_inst=max_inst)[0]

    @torch.inference_mode()
    def predict_click_find_all(
        self,
        click_xy: tuple[float, float] | np.ndarray,
        point_labels: np.ndarray | None = None,
        threshold: float = 0.35,
        max_inst: int = 50,
    ) -> dict[str, Any]:
        self._require_image()
        pts = np.asarray(click_xy, dtype=np.float32).reshape(-1, 2)
        lbls = np.ones((len(pts),), dtype=np.int64) if point_labels is None else np.asarray(point_labels, dtype=np.int64).reshape(-1)
        seed_mask, seed_iou, _ = self.predict_points(pts, lbls, multimask_output=(len(pts) == 1))
        oh, ow = self._state["orig_hw"]
        ys, xs = np.where(seed_mask)
        if len(xs) > 0:
            seed_box = np.array([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())], dtype=np.float32)
        else:
            x0, y0 = float(pts[0, 0]), float(pts[0, 1])
            seed_box = np.array([max(0.0, x0 - 8.0), max(0.0, y0 - 8.0), min(float(ow), x0 + 8.0), min(float(oh), y0 + 8.0)], dtype=np.float32)
        ex_out = self.predict_exemplar(seed_box, threshold=threshold, max_inst=max_inst)
        ex_out["seed_mask"] = seed_mask
        ex_out["seed_box"] = seed_box
        ex_out["seed_iou"] = float(seed_iou)
        ex_out["union_mask"] = np.logical_or(ex_out["union_mask"], seed_mask)
        if bool(seed_mask.any()):
            ex_out["present"] = True
        return ex_out
