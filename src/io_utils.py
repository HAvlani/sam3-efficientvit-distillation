"""Image letterbox preprocessing, mask unpadding, zip I/O, and tokenizer utilities."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from portability import AUTO_REPOS_DIR, ensure_repo_paths

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class LazyZipReader:
    """Process-safe lazy ZipFile reader (opens one handle per PID for multi-worker DataLoaders)."""

    def __init__(self, zip_path: str | Path):
        self.zip_path = str(zip_path)
        self._zf: zipfile.ZipFile | None = None
        self._pid: int | None = None

    def _get_zf(self) -> zipfile.ZipFile:
        pid = os.getpid()
        if self._zf is None or self._pid != pid:
            if self._zf is not None:
                with contextlib.suppress(Exception):
                    self._zf.close()
            self._zf = zipfile.ZipFile(self.zip_path, "r")
            self._pid = pid
        return self._zf

    def namelist(self) -> list[str]:
        return self._get_zf().namelist()

    def read_rgb(self, member: str) -> np.ndarray:
        raw = self._get_zf().read(member)
        with Image.open(io.BytesIO(raw)) as im:
            return np.array(im.convert("RGB"), dtype=np.uint8)

    def read_mask(self, member: str) -> np.ndarray:
        raw = self._get_zf().read(member)
        with Image.open(io.BytesIO(raw)) as im:
            arr = np.array(im.convert("L"), dtype=np.uint8)
        return arr > 127


def build_sam3_tokenizer(repos_dir: str | Path = AUTO_REPOS_DIR) -> Any:
    """Build SAM 3's exact BPE `SimpleTokenizer` directly from `sam3/assets` without loading `sam3.pt`."""
    ensure_repo_paths(str(repos_dir))
    import sam3 as _sam3_pkg
    from sam3.model.tokenizer_ve import SimpleTokenizer

    bpe_path = Path(_sam3_pkg.__file__).resolve().parent / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    return SimpleTokenizer(bpe_path=str(bpe_path))


def letterbox_rgb(
    rgb: np.ndarray,
    img_size: int = 896,
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    """Resize aspect-preservingly so `max(h, w) == img_size` and zero-pad bottom/right to `(img_size, img_size)`."""
    h, w = rgb.shape[:2]
    scale = float(img_size) / float(max(h, w))
    nh = min(img_size, max(1, int(round(h * scale))))
    nw = min(img_size, max(1, int(round(w * scale))))
    resized = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    canvas = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, (nh, nw), (h, w)


def preprocess_letterbox(
    rgb: np.ndarray,
    img_size: int = 896,
) -> tuple[torch.Tensor, tuple[int, int], tuple[int, int]]:
    """Resize aspect-preservingly so `max(h, w) == img_size`, ImageNet-normalize, and zero-pad bottom/right."""
    h, w = rgb.shape[:2]
    scale = float(img_size) / float(max(h, w))
    nh = min(img_size, max(1, int(round(h * scale))))
    nw = min(img_size, max(1, int(round(w * scale))))
    if not rgb.flags.writeable:
        rgb = np.ascontiguousarray(rgb).copy()
    t = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
    t = F.interpolate(
        t.unsqueeze(0),
        size=(nh, nw),
        mode="bilinear",
        align_corners=False,
        antialias=(t.device.type != "mps"),
    ).squeeze(0)
    t = TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)
    pad_b, pad_r = img_size - nh, img_size - nw
    if pad_b > 0 or pad_r > 0:
        t = F.pad(t, (0, pad_r, 0, pad_b), value=0.0)
    return t, (nh, nw), (h, w)


def unpad_mask_logits(
    logits_224: torch.Tensor,
    nh: int,
    nw: int,
    orig_h: int,
    orig_w: int,
    img_size: int = 896,
    max_chunk: int = 16,
) -> np.ndarray:
    """Official SAM/EfficientViT-SAM two-step mask unpadding (`224 -> img_size -> [:nh, :nw] -> (orig_h, orig_w)`)."""
    n = logits_224.shape[0]
    if n == 0:
        return np.zeros((0, orig_h, orig_w), dtype=bool)
    if logits_224.device.type == "mps":
        logits_224 = logits_224.float().cpu()
    parts = []
    for s in range(0, n, max_chunk):
        c = logits_224[s : min(n, s + max_chunk)].unsqueeze(1).float()
        up_pad = F.interpolate(c, size=(img_size, img_size), mode="bilinear", align_corners=False)
        cropped = up_pad[:, :, : max(1, nh), : max(1, nw)]
        orig = F.interpolate(cropped, size=(orig_h, orig_w), mode="bilinear", align_corners=False).squeeze(1)
        parts.append((orig > 0.0).cpu().numpy())
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def boxes_lb_to_orig_xyxy(
    bx_norm: torch.Tensor,
    nh: int,
    nw: int,
    orig_h: int,
    orig_w: int,
    img_size: int = 896,
) -> np.ndarray:
    """Convert `[0, 1]` letterbox-normalized `xyxy` boxes `(N, 4)` to original image pixel `[x1, y1, x2, y2]`."""
    sx = float(img_size) / max(1, nw)
    sy = float(img_size) / max(1, nh)
    b = bx_norm.float().cpu().numpy().copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]] * sx * orig_w, 0.0, orig_w)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]] * sy * orig_h, 0.0, orig_h)
    return b


def unpack_grounding_outputs(
    out: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract `(pres_prob (N,), cond_prob (N, Q), joint_prob (N, Q), boxes_xyxy_norm (N, Q, 4))` in float32."""
    from sam3.model.box_ops import box_cxcywh_to_xyxy

    pres = out["presence_logit_dec"].float().sigmoid().squeeze(-1)
    cond = out["pred_logits"].float().sigmoid().squeeze(-1)
    joint = cond * pres.unsqueeze(1)
    boxes = (
        out["pred_boxes_xyxy"].float()
        if "pred_boxes_xyxy" in out
        else box_cxcywh_to_xyxy(out["pred_boxes"].float())
    ).clamp(0.0, 1.0)
    return pres, cond, joint, boxes


def collate_text_cache(
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concatenate cached `(lf_i (L_i, 1, D), lm_i (1, L_i))` pairs safely when causal trimming produces variable `L_i`."""
    max_l = max(int(p[0].shape[0]) for p in pairs)
    if all(int(p[0].shape[0]) == max_l for p in pairs):
        return (
            torch.cat([p[0] for p in pairs], dim=1),
            torch.cat([p[1] for p in pairs], dim=0),
        )
    lfs, lms = [], []
    for lf_i, lm_i in pairs:
        li = int(lf_i.shape[0])
        if li < max_l:
            pad_n = max_l - li
            lf_i = F.pad(lf_i, (0, 0, 0, 0, 0, pad_n), value=0.0)
            lm_i = F.pad(lm_i, (0, pad_n), value=True)
        lfs.append(lf_i)
        lms.append(lm_i)
    return torch.cat(lfs, dim=1), torch.cat(lms, dim=0)

