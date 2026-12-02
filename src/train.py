"""Clean Zero-Label 3-Phase Distillation Pipeline for `SAM3StudentModel` (`--phase pyramid | grounding | interactive`).

100% Zero Human Labels — trained strictly on unlabeled RGB images + frozen SAM 3 teacher predictions:
  1. `pyramid` (Batched Dual-Pyramid KD, `bs=8..32`):
     - Aligns `[fpn0, fpn1, fpn2]` to SAM 3 `backbone_fpn` AND `[hr0, hr1, emb2]` to `sam2_backbone_out`
       with vectorized letterbox-weighted KD (`pad_weight=0.25` on global-attention `56^2` maps `fpn2`/`emb2`
       so frozen DETR without padding masks never gets poisoned by unconstrained border tokens; `pad_weight=0.10`
       on high-res conv pyramid maps `fpn1`/`fpn0`/`hr1`/`hr0` for clean GroupNorm stats) using LayerNorm MSE
       + Cosine + Raw MSE + `0.5x` Spatial Gradient loss.
     - Copies pretrained SAM 3 `6E/6D` DETR, `SequenceGeometryEncoder`, `dot_prod_scoring`,
       `UniversalSegmentationHead` (`2.30M`), `PromptEncoder`, and `MaskDecoder` directly from `sam3.pt`.
  2. `grounding` (Zero-Label Open-Vocab Teacher-Scored Grounding + `F_fused` + `UniversalSegmentationHead` KD):
     - Samples candidate phrases from a standalone open-vocabulary concept list (`--vocab_file` or built-in
       curated object/part/attribute bank — zero human annotation JSON reads!) and scores/selects high-value
       teacher positives + hard negatives per unlabeled image directly with the SAM 3 teacher.
     - Vectorizes `B` images x `M` selected prompts in ONE batched student pass (`T=1,2` logit KD on
       `presence_logit_dec`, smooth probability-weighted top-`K` Hungarian matching down to `joint_t > 0.12`,
       multi-layer decoder query alignment, `F_fused` KD, and IoU-gated `UniversalSegmentationHead` KD).
  3. `interactive` (Zero-Label Pure Interactive `MaskDecoder` KD, `0.00%` Grounding Drift):
     - Freezes `trunk`, `encode_p2`, concept-only neck heads, `grounding_head`, and `text_encoder`.
     - Generates candidate instance/part masks and boxes purely from automatic SAM 3 teacher point-grid
       proposals (`ti > 0.86`, area `>= 16`) on raw unlabeled `train2017` + `HQSeg` RGB images, and supervises
       `1/2/3-click` DT corrective rollouts + `box` (`multimask_output=False` & `True`) strictly from teacher masks.
"""
from __future__ import annotations

import argparse
import contextlib
import inspect
import io
import json
import math
import os
import random
import re
import sys
import time
import types
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset

from model import (
    AUTO_DATA_DIR,
    AUTO_REPOS_DIR,
    SAM3StudentModel,
    build_sam3_tokenizer,
    cuda_supports_hw_bf16,
    letterbox_rgb,
    load_student_model,
    preprocess_letterbox,
)

Image.MAX_IMAGE_PIXELS = None
POS_CONCEPTS_FILENAME = "pos_concepts.json"


def ensure_repo_paths(repos_dir: str | Path) -> None:
    """Register local `efficientvit` and `sam3` repos on `sys.path` with lightweight Triton/ONNX shims."""
    try:
        import triton  # noqa: F401
    except ImportError:
        if "triton" not in sys.modules:
            tl_mod = types.ModuleType("triton.language")
            tl_mod.constexpr = int  # type: ignore[attr-defined]
            tr_mod = types.ModuleType("triton")
            tr_mod.jit = lambda fn=None, **_kw: (fn if fn is not None else (lambda f: f))  # type: ignore[attr-defined]
            tr_mod.autotune = lambda **_kw: (lambda f: f)  # type: ignore[attr-defined]
            tr_mod.heuristics = lambda *_a, **_kw: (lambda f: f)  # type: ignore[attr-defined]
            tr_mod.Config = lambda *_a, **_kw: None  # type: ignore[attr-defined]
            tr_mod.cdiv = lambda x, y: (x + y - 1) // y  # type: ignore[attr-defined]
            tr_mod.next_power_of_2 = lambda n: 1 << (max(1, n) - 1).bit_length()  # type: ignore[attr-defined]
            tr_mod.language = tl_mod  # type: ignore[attr-defined]
            sys.modules["triton"] = tr_mod
            sys.modules["triton.language"] = tl_mod

    try:
        import onnx  # noqa: F401
    except Exception:
        if "onnx" not in sys.modules:
            sys.modules["onnx"] = types.ModuleType("onnx")

    base = Path(repos_dir)
    for sub in ("efficientvit", "sam3"):
        p = str(base / sub)
        if p not in sys.path:
            sys.path.insert(0, p)


def reset_leaked_cuda_autocast() -> None:
    """Unwind any leaked global `torch.autocast('cuda').__enter__()` from SAM 3 imports/builders."""
    def _nesting() -> int:
        n1 = torch.autocast_increment_nesting()
        torch.autocast_decrement_nesting()
        return n1 - 1

    while _nesting() > 0:
        torch.autocast_decrement_nesting()
    if torch.cuda.is_available():
        torch.set_autocast_enabled("cuda", False)
    torch.set_autocast_enabled("cpu", False)
    torch.set_autocast_cache_enabled(True)
    torch.clear_autocast_cache()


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


def build_lr_lambda(warmup_steps: int, total_steps: int):
    """Linear warmup followed by cosine decay down to `0.05 * lr`."""
    def _fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
    return _fn


def valid_mask_loss(
    logits: torch.Tensor, target_logits: torch.Tensor, target_bin: torch.Tensor, nh: int, nw: int
) -> torch.Tensor:
    """Compute `BCE + 0.5*soft_BCE + Dice + 0.4*boundary_BCE` inside valid letterbox region `[:nh, :nw]`."""
    lg = logits[..., :nh, :nw].float()
    tb = target_bin[..., :nh, :nw].float()
    ts = torch.sigmoid(target_logits[..., :nh, :nw].float())
    bce = F.binary_cross_entropy_with_logits(lg, tb) + 0.5 * F.binary_cross_entropy_with_logits(lg, ts)
    pr = lg.sigmoid().reshape(-1, nh * nw)
    tg = tb.reshape(-1, nh * nw)
    inter = (pr * tg).sum(dim=1)
    denom = pr.sum(dim=1) + tg.sum(dim=1)
    dice = (1.0 - (2.0 * inter + 1e-5) / (denom + 1e-5)).mean()

    lg_4d = lg.reshape(-1, 1, nh, nw)
    tb_4d = tb.reshape(-1, 1, nh, nw)
    dil = F.max_pool2d(tb_4d, kernel_size=3, stride=1, padding=1)
    ero = -F.max_pool2d(-tb_4d, kernel_size=3, stride=1, padding=1)
    bnd = (dil - ero) > 0.5
    bnd_bce = F.binary_cross_entropy_with_logits(lg_4d[bnd], tb_4d[bnd]) if bnd.any() else 0.0
    return bce + dice + 0.4 * bnd_bce


def valid_dice_only(logits: torch.Tensor, target_bin: torch.Tensor, nh: int, nw: int) -> torch.Tensor:
    pr = logits[..., :nh, :nw].float().sigmoid().reshape(-1, nh * nw)
    tg = target_bin[..., :nh, :nw].float().reshape(-1, nh * nw)
    inter = (pr * tg).sum(dim=1)
    denom = pr.sum(dim=1) + tg.sum(dim=1)
    return (1.0 - (2.0 * inter + 1e-5) / (denom + 1e-5)).mean()


@torch.no_grad()
def compute_actual_iou(logits: torch.Tensor, target_bin: torch.Tensor, nh: int, nw: int) -> torch.Tensor:
    """Compute binary IoU `(B, K)` between student mask logits and target inside `[:nh, :nw]`."""
    p = (logits[..., :nh, :nw] > 0.0).float()
    t = (target_bin[..., :nh, :nw] > 0.5).float()
    inter = (p * t).flatten(-2).sum(dim=-1)
    union = ((p + t) > 0.0).float().flatten(-2).sum(dim=-1).clamp(min=1.0)
    return inter / union


def _sample_dt_peak(region_bool: np.ndarray, rng: random.Random, top_frac: float = 0.65) -> tuple[float, int, int]:
    """Compute Euclidean distance transform on `region_bool` and sample near its interior center."""
    if not region_bool.any():
        return 0.0, 0, 0
    h, w = region_bool.shape
    padded = np.pad(region_bool.astype(np.uint8), ((1, 1), (1, 1)), mode="constant", constant_values=0)
    dt = cv2.distanceTransform(padded, cv2.DIST_L2, 0)[1 : h + 1, 1 : w + 1]
    max_dt = float(dt.max())
    if max_dt <= 0.0:
        ys, xs = np.nonzero(region_bool)
        k = rng.randrange(len(ys))
        return 0.5, int(xs[k]), int(ys[k])
    ys, xs = np.nonzero(dt >= top_frac * max_dt)
    k = rng.randrange(len(ys))
    return max_dt, int(xs[k]), int(ys[k])


def sample_error_click(
    target_bin: torch.Tensor,
    pred_logits: torch.Tensor,
    nh224: int,
    nw224: int,
    rng: random.Random,
    fallback_xy: tuple[float, float],
    clicked_yx: set[tuple[int, int]] | None = None,
) -> tuple[float, float, int]:
    """Distance-transform corrective click (`fn_dt >= fp_dt` + interior jitter)."""
    tgt = (target_bin[:nh224, :nw224] > 0.5).cpu().numpy()
    prd = (pred_logits[:nh224, :nw224] > 0.0).cpu().numpy()
    not_clicked = np.ones_like(tgt, dtype=bool)
    if clicked_yx:
        for cy, cx in clicked_yx:
            not_clicked[max(0, cy - 1) : min(nh224, cy + 2), max(0, cx - 1) : min(nw224, cx + 2)] = False
    fn = tgt & (~prd) & not_clicked
    fp = (~tgt) & prd & not_clicked
    fn_dt, fn_x, fn_y = _sample_dt_peak(fn, rng)
    fp_dt, fp_x, fp_y = _sample_dt_peak(fp, rng)
    if fn_dt == 0.0 and fp_dt == 0.0:
        return fallback_xy[0], fallback_xy[1], 1
    x, y, lbl = (fn_x, fn_y, 1) if (fn_dt >= fp_dt and fn_dt > 0.0) else (fp_x, fp_y, 0)
    if clicked_yx is not None:
        clicked_yx.add((y, x))
    return float(x) * 4.0 + 2.0, float(y) * 4.0 + 2.0, lbl


BANNED_SUBSTRINGS: frozenset[str] = frozenset({
    "baseball helmet", "double decker", "wearing glasses", "wooden furniture",
    "front wheel", "white shirt", "green grass", "traffic sign", "brick wall",
    "animal head", "metallic pole", "blue sky", "building facade", "tree branch",
    "car headlight", "footwear", "baseball cap", "wooden bench", "eyeglasses", "striped animal",
})
COLORS: tuple[str, ...] = (
    "red", "blue", "green", "yellow", "white", "black", "brown", "gray",
    "orange", "pink", "silver", "dark", "golden", "purple", "beige",
)
MATERIALS: tuple[str, ...] = (
    "wooden", "metal", "metallic", "plastic", "glass", "ceramic", "leather",
    "brick", "stone", "rubber", "fabric", "paper", "concrete", "steel",
)


def is_leaked(phrase: str) -> bool:
    pl = phrase.lower().strip()
    return any(b in pl for b in BANNED_SUBSTRINGS)


ZERO_LABEL_ANCHOR_CONCEPTS: tuple[str, ...] = (
    "person", "man", "woman", "child", "car", "truck", "bus", "bicycle", "motorcycle",
    "chair", "table", "couch", "bed", "bottle", "cup", "bowl", "plate", "glass",
    "window", "door", "wall", "floor", "ceiling", "building", "house", "road", "sidewalk",
    "tree", "plant", "grass", "sky", "cloud", "water", "light", "lamp", "sign", "pole",
    "fence", "bag", "backpack", "shirt", "jacket", "pants", "shoes", "hat", "hand", "face", "hair",
)
ZERO_LABEL_OBJECT_CONCEPTS: tuple[str, ...] = (
    "dog", "cat", "bird", "horse", "cow", "sheep", "elephant", "bear", "zebra", "giraffe",
    "duck", "goose", "fish", "butterfly", "insect", "train", "airplane", "boat", "ship", "helicopter",
    "skateboard", "surfboard", "snowboard", "skis", "stroller", "wheelchair", "tractor", "trailer", "van",
    "bench", "desk", "cabinet", "shelf", "bookshelf", "drawer", "wardrobe", "nightstand", "stool", "armchair",
    "pillow", "cushion", "blanket", "curtain", "blinds", "rug", "carpet", "mirror", "clock", "vase",
    "potted plant", "flower", "painting", "picture frame", "poster", "television", "computer monitor", "laptop",
    "keyboard", "computer mouse", "cell phone", "camera", "remote control", "microphone", "speaker", "headphones",
    "book", "notebook", "newspaper", "magazine", "box", "cardboard box", "basket", "bucket", "trash can",
    "suitcase", "handbag", "umbrella", "wallet", "helmet", "sunglasses", "tie", "scarf", "gloves", "belt",
    "watch", "fork", "knife", "spoon", "tray", "cutting board", "pot", "pan", "kettle", "toaster",
    "microwave", "oven", "refrigerator", "sink", "faucet", "towel", "soap dispenser", "toothbrush",
    "apple", "banana", "orange", "strawberry", "lemon", "broccoli", "carrot", "tomato", "pizza", "sandwich",
    "burger", "hot dog", "cake", "donut", "bread", "cheese", "egg", "coffee mug", "wine glass",
    "traffic light", "stop sign", "street sign", "fire hydrant", "parking meter", "street lamp", "traffic cone",
    "bridge", "tower", "statue", "fountain", "tent", "flag", "balloon", "kite", "sports ball",
    "tennis racket", "baseball bat", "baseball glove", "frisbee", "guitar", "piano", "drum", "scissors",
    "teddy bear", "toy", "candle", "lantern", "ladder", "rope", "chain", "pipe", "wire", "rock", "mountain", "sand", "snow",
)
ZERO_LABEL_PART_CONCEPTS: tuple[str, ...] = (
    "wheel", "car wheel", "bicycle wheel", "tire", "windshield", "car door", "car window", "car roof",
    "car bumper", "side mirror", "license plate", "steering wheel", "taillight", "bicycle frame",
    "bicycle seat", "bicycle handlebar", "person head", "person arm", "person leg", "person foot",
    "shirt sleeve", "jacket collar", "shoe sole", "pocket", "strap", "handle", "bag strap", "door handle",
    "cup handle", "chair back", "chair leg", "table leg", "tabletop", "bottle cap", "bottle label", "lid",
    "spout", "dog ear", "dog tail", "cat ear", "cat tail", "bird wing", "bird beak", "horse leg",
    "tree trunk", "leaf", "flower petal", "house roof", "house window", "stone bridge", "train track",
)
ZERO_LABEL_ATTR_CONCEPTS: tuple[str, ...] = (
    "red car", "white car", "black car", "silver car", "blue car", "wooden table", "wooden chair",
    "wooden door", "wooden fence", "metal fence", "metal gate", "glass window", "glass bottle",
    "glass table", "plastic bottle", "plastic chair", "leather bag", "leather couch", "ceramic bowl",
    "ceramic plate", "stone wall", "paved road", "tall building", "small dog", "black dog", "brown horse",
    "white plate", "black shoes", "blue jacket", "red shirt", "black shirt", "open door", "closed window",
    "parked car", "walking person", "red object", "white object", "black object", "wooden object", "metal object",
)
ZERO_LABEL_PARTS_SHORT: tuple[str, ...] = (
    "wheel", "handle", "door", "window", "leg", "head", "ear", "tail", "wing", "roof", "lid", "strap", "edge", "top",
)
DEFAULT_ZERO_LABEL_VOCAB: tuple[str, ...] = tuple(
    p
    for p in dict.fromkeys(
        (*ZERO_LABEL_ANCHOR_CONCEPTS, *ZERO_LABEL_OBJECT_CONCEPTS, *ZERO_LABEL_PART_CONCEPTS, *ZERO_LABEL_ATTR_CONCEPTS)
    )
    if not is_leaked(p)
)


def load_zero_label_vocab(vocab_file: str | Path = "") -> dict[str, list[str]]:
    """Load standalone open-vocabulary concept lists from `--vocab_file` (`.json`/`.txt`) or curated built-ins."""
    vf = str(vocab_file).strip()
    if vf:
        p = Path(vf)
        if not p.exists():
            raise FileNotFoundError(f"Missing --vocab_file: {p}")
        if p.suffix.lower() == ".json":
            raw = json.loads(p.read_text())
            if isinstance(raw, dict):
                seq = raw.get("phrases") or raw.get("concepts") or raw.get("vocab") or []
            elif isinstance(raw, list):
                seq = raw
            else:
                raise ValueError(f"Unsupported JSON format in {p}")
            phrases = [str(x).strip().lower() for x in seq if str(x).strip()]
        else:
            phrases = [
                ln.strip().lower()
                for ln in p.read_text().splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")
            ]
        clean = [ph for ph in dict.fromkeys(phrases) if len(ph) >= 2 and not is_leaked(ph)]
        if not clean:
            raise ValueError(f"No valid leak-free concept phrases found in {p}")
        return {"custom": clean, "all": clean}

    return {
        "anchor": [p for p in ZERO_LABEL_ANCHOR_CONCEPTS if not is_leaked(p)],
        "object": [p for p in ZERO_LABEL_OBJECT_CONCEPTS if not is_leaked(p)],
        "part": [p for p in ZERO_LABEL_PART_CONCEPTS if not is_leaked(p)],
        "attr": [p for p in ZERO_LABEL_ATTR_CONCEPTS if not is_leaked(p)],
        "all": list(DEFAULT_ZERO_LABEL_VOCAB),
    }


def sample_zero_label_candidates(
    vocab: dict[str, list[str]],
    rng: random.Random,
    k_pool: int,
    known_pos: list[str] | None = None,
) -> list[str]:
    """Sample `k_pool` diverse open-vocab candidate phrases per unlabeled image (zero human labels).

    When `known_pos` has `>= 2` verified positives, seeds `min(2, k_pool)` known positives and fills the
    remaining `k_pool - 2` slots with random negatives from `vocab` (excluding `known_pos`), allowing
    `run_phase_grounding` to cut `k_pool` from `vocab_pool_size` (`8`) down to `m_per_img` (`4`).
    """
    k_eff = max(1, int(k_pool))
    out: list[str] = []
    seen: set[str] = set()
    hard_mods = tuple(COLORS[:10]) + tuple(MATERIALS[:8])

    def _push(ph: str) -> None:
        s = ph.strip().lower()
        if s and s not in seen and not is_leaked(s):
            seen.add(s)
            out.append(s)

    pos_clean = [kp.strip().lower() for kp in dict.fromkeys(known_pos or []) if kp.strip() and not is_leaked(kp)]
    known_set = set(pos_clean)

    if pos_clean:
        pos_shuf = list(pos_clean)
        rng.shuffle(pos_shuf)
        n_pos_keep = min(2, len(pos_shuf), k_eff) if len(pos_shuf) >= 2 else min(1, k_eff)
        for kp in pos_shuf[:n_pos_keep]:
            _push(kp)
        if len(pos_shuf) < 2 and len(out) < k_eff and "custom" not in vocab:
            base_nouns = [kp for kp in pos_shuf if " " not in kp] or pos_shuf
            base = rng.choice(base_nouns)
            for _ in range(4):
                cand_attr = f"{rng.choice(hard_mods)} {base}"
                if not is_leaked(cand_attr):
                    _push(cand_attr)
                    break
            if " " not in base and len(out) < k_eff:
                for _ in range(4):
                    cand_part = f"{base} {rng.choice(ZERO_LABEL_PARTS_SHORT)}"
                    if not is_leaked(cand_part):
                        _push(cand_part)
                        break

    def _push_neg(ph: str) -> None:
        s = ph.strip().lower()
        if s and s not in known_set:
            _push(s)

    if "custom" in vocab:
        pool = [p for p in vocab["custom"] if p not in known_set]
        if len(pool) <= k_eff - len(out):
            for ph in pool:
                _push_neg(ph)
        elif k_eff > len(out):
            for ph in rng.sample(pool, k=min(len(pool), k_eff - len(out) + 2)):
                if len(out) >= k_eff:
                    break
                _push_neg(ph)
    elif len(out) < k_eff:
        rem = k_eff - len(out)
        anc, obj, prt, atr = vocab["anchor"], vocab["object"], vocab["part"], vocab["attr"]
        n_anc = max(1, round(0.38 * rem))
        n_obj = max(1, round(0.37 * rem))
        n_prt = max(1, rem // 6) if rem >= 4 else 0
        for pool, cnt in ((anc, n_anc), (obj, n_obj), (prt, n_prt), (atr, rem)):
            if len(out) >= k_eff or cnt <= 0 or not pool:
                continue
            for ph in rng.sample(pool, k=min(len(pool), cnt + 2)):
                if len(out) >= k_eff:
                    break
                _push_neg(ph)

    neg_all = [p for p in vocab["all"] if p not in known_set]
    for _ in range(64):
        if len(out) >= k_eff or not neg_all:
            break
        _push_neg(rng.choice(neg_all))
    all_pool = vocab["all"]
    for _ in range(64):
        if len(out) >= min(k_eff, len(all_pool)) or not all_pool:
            break
        _push(rng.choice(all_pool))
    return out[:k_eff]


def resolve_step_candidates(
    base_cand_ps: list[list[str]],
    step_img_keys: list[str],
    pos_memory: dict[str, list[str]],
    vocab: dict[str, list[str]],
    rng: random.Random,
    m_per_img: int,
    vocab_pool_size: int = 8,
) -> list[list[str]]:
    """Sample `k_pool = m_per_img` once `pos_memory` has `>= 2` verified positives for an image (`2x` faster DETR)."""
    m_eff = max(1, int(m_per_img))
    full_pool = max(m_eff, int(vocab_pool_size))
    out: list[list[str]] = []
    for bi, base_cp in enumerate(base_cand_ps):
        known = pos_memory.get(step_img_keys[bi]) if bi < len(step_img_keys) else None
        if known and len(known) >= 2:
            out.append(sample_zero_label_candidates(vocab, rng, k_pool=m_eff, known_pos=known))
        elif known:
            out.append(sample_zero_label_candidates(vocab, rng, k_pool=max(len(base_cp), full_pool), known_pos=known))
        else:
            out.append(list(base_cp))
    return out


def load_pos_concepts_cache(cache_dir: str | Path = "") -> dict[str, list[str]]:
    """Safely reload persisted `{img_key: [verified_pos_phrases...]}` from `<cache_dir>/pos_concepts.json`."""
    if not str(cache_dir).strip():
        return {}
    p = Path(cache_dir) / POS_CONCEPTS_FILENAME
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    entries = raw.get("pos_concepts", raw) if isinstance(raw.get("pos_concepts"), dict) else raw
    out: dict[str, list[str]] = {}
    for k, vals in entries.items():
        if not isinstance(k, str) or not k.strip() or not isinstance(vals, list):
            continue
        clean = [s.strip().lower() for s in vals if isinstance(s, str) and len(s.strip()) >= 2 and not is_leaked(s)]
        dedup = list(dict.fromkeys(clean))[:12]
        if dedup:
            out[k.strip()] = dedup
    return out


def save_pos_concepts_cache(
    cache_dir: str | Path,
    pos_memory: dict[str, list[str]],
    rank: int = 0,
) -> Path | None:
    """Atomically write `<cache_dir>/pos_concepts.json` on rank 0 (merging any previously persisted entries)."""
    if rank != 0 or not str(cache_dir).strip():
        return None
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    out_p = cdir / POS_CONCEPTS_FILENAME
    merged = load_pos_concepts_cache(cdir)
    for k, vals in pos_memory.items():
        if not isinstance(k, str) or not k.strip() or not isinstance(vals, list):
            continue
        clean = [s.strip().lower() for s in vals if isinstance(s, str) and len(s.strip()) >= 2 and not is_leaked(s)]
        if clean:
            prev = merged.get(k.strip(), [])
            merged[k.strip()] = list(dict.fromkeys([*clean, *prev]))[:12]
    tmp_p = cdir / f".{POS_CONCEPTS_FILENAME}.tmp.{os.getpid()}"
    tmp_p.write_text(json.dumps(merged, sort_keys=True), encoding="utf-8")
    os.replace(tmp_p, out_p)
    return out_p


def _sync_and_save_pos_concepts(
    cache_dir: str | Path,
    pos_memory: dict[str, list[str]],
    rank: int = 0,
    world_size: int = 1,
) -> Path | None:
    """Merge `pos_memory` across distributed ranks (when active) and atomically persist on rank 0."""
    if not str(cache_dir).strip():
        return None
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        gathered: list[dict[str, list[str]]] = [{} for _ in range(world_size)]
        dist.all_gather_object(gathered, pos_memory)
        for d in gathered:
            if isinstance(d, dict):
                for k, vals in d.items():
                    if vals:
                        prev = pos_memory.get(k, [])
                        pos_memory[k] = list(dict.fromkeys([*prev, *vals]))[:12]
    return save_pos_concepts_cache(cache_dir, pos_memory, rank=rank)


def select_prompts_from_teacher_scores(
    cand_phrases: list[str],
    pres_probs: np.ndarray | list[float],
    max_joint_probs: np.ndarray | list[float],
    m_select: int,
    pos_joint_thr: float = 0.12,
    strong_pos_thr: float = 0.30,
    neg_pres_thr: float = 0.12,
) -> tuple[list[int], list[str], list[str]]:
    """Select `m_select` prompts per image from SAM 3 teacher scores (verified positives + hardest negatives)."""
    m_eff = max(1, int(m_select))
    uniq_idx: list[int] = []
    seen_p: set[str] = set()
    for i, ph in enumerate(cand_phrases):
        if ph not in seen_p:
            seen_p.add(ph)
            uniq_idx.append(i)

    pres_arr = np.asarray(pres_probs, dtype=np.float32)
    joint_arr = np.asarray(max_joint_probs, dtype=np.float32)

    pos_idx = [i for i in uniq_idx if float(pres_arr[i]) > pos_joint_thr and float(joint_arr[i]) > pos_joint_thr]
    pos_idx.sort(
        key=lambda i: (
            1 if float(joint_arr[i]) >= strong_pos_thr else 0,
            float(joint_arr[i]) + (0.04 if (" " in cand_phrases[i] and float(joint_arr[i]) >= strong_pos_thr) else 0.0),
        ),
        reverse=True,
    )
    strong_pos = [cand_phrases[i] for i in pos_idx if float(joint_arr[i]) >= strong_pos_thr]

    if len(uniq_idx) <= m_eff:
        return uniq_idx, [cand_phrases[i] for i in uniq_idx], strong_pos

    neg_idx = [i for i in uniq_idx if float(pres_arr[i]) < neg_pres_thr and i not in pos_idx]
    neg_idx.sort(key=lambda i: max(float(pres_arr[i]), float(joint_arr[i])), reverse=True)
    pos_neg_set = set(pos_idx) | set(neg_idx)
    ambig_idx = [i for i in uniq_idx if i not in pos_neg_set]
    ambig_idx.sort(key=lambda i: float(joint_arr[i]), reverse=True)

    reserve_neg = 1 if (m_eff >= 2 and len(neg_idx) > 0) else 0
    max_pos = max(1, m_eff - reserve_neg)
    chosen: list[int] = list(pos_idx[:max_pos])
    for pool in (neg_idx, pos_idx[max_pos:], ambig_idx):
        for i in pool:
            if len(chosen) >= m_eff:
                break
            chosen.append(i)
    return chosen[:m_eff], [cand_phrases[i] for i in chosen[:m_eff]], strong_pos


def list_unlabeled_zip_images(zip_path: str | Path) -> list[str]:
    """List RGB image members directly from a `.zip` archive without opening any annotation files."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        return sorted(
            n
            for n in zf.namelist()
            if not n.endswith("/")
            and "__MACOSX" not in n
            and not Path(n).name.startswith("._")
            and n.lower().endswith((".jpg", ".jpeg", ".png"))
        )


def list_unlabeled_hqseg_train_images(
    dis_zip_path: str | Path,
    thin_zip_path: str | Path,
) -> list[tuple[str, str]]:
    """Index raw train-split RGB image members `(zip_path, img_member)` from HQSeg archives (zero mask files)."""
    items: list[tuple[str, str]] = []
    if os.path.exists(dis_zip_path):
        zp = str(dis_zip_path)
        with zipfile.ZipFile(zp, "r") as zf:
            for n in sorted(zf.namelist()):
                low = n.lower()
                if (
                    not n.endswith("/")
                    and "__MACOSX" not in n
                    and "DIS-TR/" in n
                    and "/im/" in low
                    and low.endswith((".jpg", ".jpeg", ".png"))
                ):
                    items.append((zp, n))

    if os.path.exists(thin_zip_path):
        zp = str(thin_zip_path)
        with zipfile.ZipFile(zp, "r") as zf:
            for n in sorted(zf.namelist()):
                low = n.lower()
                if n.endswith("/") or "__MACOSX" in n or not low.endswith((".jpg", ".jpeg", ".png")):
                    continue
                if ("HRSOD/" in n and "/images/" in low) or ("ThinObject5K/" in n and "/images_train/" in low):
                    items.append((zp, n))
    return items


class UnlabeledMultiZipDataset(Dataset):
    """PID-safe raw RGB loader over `(zip_path, img_member)` pairs (zero mask files opened)."""

    def __init__(self, items: list[tuple[str, str]]):
        self.items = items
        self._readers: dict[tuple[int, str], LazyZipReader] = {}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        zp, img_m = self.items[idx]
        rk = (os.getpid(), zp)
        reader = self._readers.get(rk)
        if reader is None:
            reader = LazyZipReader(zp)
            self._readers[rk] = reader
        return {
            "id": f"{Path(zp).stem}:{img_m}",
            "image": reader.read_rgb(img_m),
        }


def _amp_ctx(device: str, amp_dtype: torch.dtype):
    if str(device).startswith("cuda"):
        return torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False)
    return contextlib.nullcontext()


def _fp32_ctx(device: str):
    if str(device).startswith("cuda"):
        return torch.autocast("cuda", enabled=False)
    return contextlib.nullcontext()


def _student_ctx(device: str, amp_dtype: torch.dtype, student_amp: bool):
    if student_amp and str(device).startswith("cuda"):
        return torch.autocast("cuda", dtype=amp_dtype, cache_enabled=False)
    return _fp32_ctx(device)


def _make_grad_scaler(device: str, amp_dtype: torch.dtype, student_amp: bool) -> torch.amp.GradScaler:
    enabled = bool(student_amp and str(device).startswith("cuda") and amp_dtype == torch.float16)
    return torch.amp.GradScaler("cuda", enabled=enabled)


def _use_student_amp(args: argparse.Namespace, device: str) -> bool:
    val = getattr(args, "student_amp", None)
    if val is None:
        return str(device).startswith("cuda")
    return bool(val) and str(device).startswith("cuda")


def init_distributed() -> tuple[int, int, int, str]:
    """Initialize `torch.distributed` when launched via `torchrun` (`WORLD_SIZE > 1`); single-GPU unchanged."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        use_cuda = torch.cuda.is_available()
        backend = "nccl" if use_cuda else "gloo"
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
        else:
            device = "cpu"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        return rank, local_rank, world_size, device
    return 0, 0, 1, ("cuda" if torch.cuda.is_available() else "cpu")


def broadcast_model_state(model: torch.nn.Module, world_size: int) -> None:
    """Broadcast parameters and buffers from rank 0 so all ranks start with identical weights."""
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return
    for t in (*model.parameters(), *model.buffers()):
        dist.broadcast(t.data, src=0)


def all_reduce_grads(params: list[torch.nn.Parameter], world_size: int) -> None:
    """Average gradients across ranks over `params` before gradient clipping (zero DDP wrapper overhead)."""
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return
    use_avg = dist.get_backend() == "nccl"
    inv_ws = 1.0 / float(world_size)
    for p in params:
        if not p.requires_grad:
            continue
        if p.grad is None:
            # Ensure every rank participates in the exact same collective sequence even if a submodule had no loss.
            p.grad = torch.zeros_like(p)
        if use_avg:
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        else:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.mul_(inv_ws)


def _sync_gn_finite(gn: torch.Tensor, device: str, world_size: int) -> bool:
    """Ensure all distributed ranks agree on whether `gn` is finite before `opt.step()`."""
    ok = bool(torch.isfinite(gn).item())
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return ok
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item() == 1)


def _backward_and_step(
    loss: torch.Tensor,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    params: list[torch.nn.Parameter],
    device: str,
    world_size: int,
    max_norm: float = 1.0,
    skip_backward: bool = False,
) -> tuple[bool, torch.Tensor]:
    """Run (scaled) backward, cross-rank grad sync, unscale before `clip_grad_norm_`, and guarded optimizer step."""
    opt.zero_grad(set_to_none=True)
    if skip_backward:
        dummy = params[0].sum() * 0.0 if params else torch.tensor(0.0, device=device, requires_grad=True)
        scaler.scale(dummy).backward()
    else:
        scaler.scale(loss).backward()
    all_reduce_grads(params, world_size)
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(params, max_norm)
    finite = _sync_gn_finite(gn, device, world_size)
    if scaler.is_enabled():
        scale_before = scaler.get_scale()
        if finite:
            scaler.step(opt)
            scaler.update()
            return bool(scaler.get_scale() >= scale_before), gn
        scaler.update(new_scale=max(1.0, scale_before * 0.5))
        return False, gn
    if finite:
        opt.step()
        return True, gn
    return False, gn


def _step_ckpt_path(out_ckpt: str | Path, step: int) -> Path:
    p = Path(out_ckpt)
    return p.with_name(f"{p.stem}_step{step}{p.suffix}")


def preprocess_teacher_letterbox(lb_rgb: np.ndarray, resolution: int = 1008) -> torch.Tensor:
    """Bit-exact tensor equivalent of `Sam3Processor.transform` on an `(img_size, img_size, 3)` uint8 letterbox."""
    t = torch.from_numpy(np.ascontiguousarray(lb_rgb)).permute(2, 0, 1)  # (3, H, W) uint8
    t = F.interpolate(
        t.unsqueeze(0), size=(resolution, resolution), mode="bilinear", align_corners=False, antialias=True
    ).squeeze(0)
    return t.to(torch.float32).mul_(2.0 / 255.0).sub_(1.0)


def extract_teacher_trunk_feat(sam3: torch.nn.Module, x_teach: torch.Tensor) -> torch.Tensor:
    """Run SAM 3 ViT-H trunk and return its terminal SimpleFPN feature map `xs[-1]` `(B, 1024, 72, 72)`."""
    xs = sam3.backbone.vision_backbone.trunk(x_teach)
    last = xs[-1]
    return getattr(last, "tensors", last)


def reconstruct_teacher_from_trunk_feat(sam3: torch.nn.Module, xs_last: torch.Tensor) -> dict[str, Any]:
    """Reconstruct all 6 SAM 3 + SAM 2 teacher FPN maps in ~2 ms from cached ViT-H `xs[-1]` `(B, 1024, 72, 72)`."""
    neck = sam3.backbone.vision_backbone
    scalp = int(getattr(sam3.backbone, "scalp", 0))
    n_levels = len(neck.convs) - scalp if scalp > 0 else len(neck.convs)

    x = xs_last.unsqueeze(0) if xs_last.ndim == 3 else xs_last
    w_param = next(neck.convs[0].parameters())
    if not (x.is_cuda and torch.is_autocast_enabled()):
        if x.dtype != w_param.dtype:
            x = x.to(dtype=w_param.dtype)
    if x.device != w_param.device:
        x = x.to(device=w_param.device)

    sam3_features: list[torch.Tensor] = []
    sam3_pos: list[torch.Tensor] = []
    sam2_features: list[torch.Tensor] | None = [] if neck.sam2_convs is not None else None
    sam2_pos: list[torch.Tensor] | None = [] if neck.sam2_convs is not None else None
    for i in range(n_levels):
        s3_out = neck.convs[i](x)
        sam3_features.append(s3_out)
        sam3_pos.append(neck.position_encoding(s3_out).to(device=s3_out.device, dtype=s3_out.dtype))
        if neck.sam2_convs is not None and sam2_features is not None and sam2_pos is not None:
            s2_out = neck.sam2_convs[i](x)
            sam2_features.append(s2_out)
            sam2_pos.append(neck.position_encoding(s2_out).to(device=s2_out.device, dtype=s2_out.dtype))

    sam2_output = None
    if sam2_features is not None and sam2_pos is not None:
        if getattr(sam3, "inst_interactive_predictor", None) is not None:
            dec = sam3.inst_interactive_predictor.model.sam_mask_decoder
            sam2_features[0] = dec.conv_s0(sam2_features[0])
            sam2_features[1] = dec.conv_s1(sam2_features[1])
        sam2_output = {
            "vision_features": sam2_features[-1],
            "vision_pos_enc": sam2_pos,
            "backbone_fpn": sam2_features,
        }
    return {
        "vision_features": sam3_features[-1],
        "vision_pos_enc": sam3_pos,
        "backbone_fpn": sam3_features,
        "sam2_backbone_out": sam2_output,
    }


def forward_teacher_image_batch(sam3: torch.nn.Module, x_teach: torch.Tensor) -> dict[str, Any]:
    """Direct GPU tensor teacher vision pass matching `Sam3Processor.set_image_batch` (including SAM2 `conv_s0`/`conv_s1`)."""
    backbone_out = sam3.backbone.forward_image(x_teach)
    if getattr(sam3, "inst_interactive_predictor", None) is not None and "sam2_backbone_out" in backbone_out:
        sam2_out = backbone_out["sam2_backbone_out"]
        dec = sam3.inst_interactive_predictor.model.sam_mask_decoder
        sam2_out["backbone_fpn"][0] = dec.conv_s0(sam2_out["backbone_fpn"][0])
        sam2_out["backbone_fpn"][1] = dec.conv_s1(sam2_out["backbone_fpn"][1])
    return backbone_out


def teacher_cache_key(item_id: str) -> str:
    """Canonical stem/id cache key (`'train2017/000000000009.jpg' -> '000000000009'`, `'DIS5K:...' -> 'DIS5K_...'`)."""
    s = str(item_id).strip()
    if ":" in s:
        prefix, member = s.split(":", 1)
        raw = f"{prefix}_{Path(member).stem}"
    else:
        raw = Path(s).stem
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


class TeacherTrunkCache:
    """PID-safe reader for precomputed FP16 `xs[-1]` `(1024, 72, 72)` shards or per-image `.pt`/`.npy` files."""

    def __init__(self, cache_dir: str | Path = ""):
        self.cache_dir = Path(cache_dir) if str(cache_dir).strip() else None
        self.enabled = bool(self.cache_dir is not None and self.cache_dir.exists())
        self.shard_map: dict[str, tuple[str, str]] = {}
        self._loose_keys: set[str] = set()
        self._readers: dict[tuple[int, str], LazyZipReader] = {}
        if self.enabled and self.cache_dir is not None:
            idx_p = self.cache_dir / "index.json"
            if idx_p.exists():
                self._merge_manifest(json.loads(idx_p.read_text()))
            for mp in sorted(self.cache_dir.glob("manifest_r*.json")):
                self._merge_manifest(json.loads(mp.read_text()))
            if not self.shard_map:
                for p in self.cache_dir.glob("*.pt"):
                    self._loose_keys.add(p.stem)
                for p in self.cache_dir.glob("*.npy"):
                    self._loose_keys.add(p.stem)

    def _merge_manifest(self, data: dict[str, Any]) -> None:
        entries = data.get("entries", data)
        for k, val in entries.items():
            if isinstance(val, list | tuple) and len(val) == 2:
                self.shard_map[str(k)] = (str(val[0]), str(val[1]))
            elif isinstance(val, str):
                self.shard_map[str(k)] = (val, f"{k}.npy")

    def has(self, item_id: str) -> bool:
        """Lustre-safe O(1) check whether `item_id` is indexed in this cache (zero per-item `stat()` RPCs)."""
        if not self.enabled:
            return False
        key = teacher_cache_key(item_id)
        return (key in self.shard_map) or (key in self._loose_keys)

    def _get_shard_reader(self, shard_name: str) -> LazyZipReader:
        assert self.cache_dir is not None
        pid = os.getpid()
        rk = (pid, shard_name)
        reader = self._readers.get(rk)
        if reader is None:
            reader = LazyZipReader(self.cache_dir / shard_name)
            self._readers[rk] = reader
        return reader

    def get(self, item_id: str) -> torch.Tensor | None:
        if not self.enabled or self.cache_dir is None:
            return None
        key = teacher_cache_key(item_id)
        loc = self.shard_map.get(key)
        if loc is not None:
            shard_fn, member = loc
            shard_p = self.cache_dir / shard_fn
            if shard_p.exists():
                raw = self._get_shard_reader(shard_fn)._get_zf().read(member)
                if member.endswith(".npy"):
                    t = torch.from_numpy(np.load(io.BytesIO(raw), allow_pickle=False))
                else:
                    t = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                return t.squeeze(0) if t.ndim == 4 and t.shape[0] == 1 else t

        for cand in (
            self.cache_dir / f"{key}.pt",
            self.cache_dir / key[:2] / f"{key}.pt",
            self.cache_dir / f"{key}.npy",
            self.cache_dir / key[:2] / f"{key}.npy",
        ):
            if cand.exists():
                if cand.suffix == ".npy":
                    t = torch.from_numpy(np.load(cand, allow_pickle=False))
                else:
                    t = torch.load(cand, map_location="cpu", weights_only=True)
                return t.squeeze(0) if t.ndim == 4 and t.shape[0] == 1 else t
        return None


def forward_or_cached_teacher_batch(
    sam3: torch.nn.Module,
    batch: dict[str, Any],
    device: str,
    non_block: bool = False,
) -> dict[str, Any]:
    """Compute teacher FPN/SAM2 maps from cached `xs[-1]` when available, seamlessly falling back to live ViT-H."""
    xs_opt: list[torch.Tensor | None] | None = batch.get("xs_cached")
    if not xs_opt or all(t is None for t in xs_opt):
        x_teach = batch["x_teach"].to(device, non_blocking=non_block)
        return forward_teacher_image_batch(sam3, x_teach)

    if all(t is not None for t in xs_opt):
        xs_batch = torch.stack([t for t in xs_opt if t is not None], dim=0).to(device, non_blocking=non_block)
        return reconstruct_teacher_from_trunk_feat(sam3, xs_batch)

    # Partial cache hit within a batch: run ViT-H trunk ONLY on cache-miss items, then reconstruct all B together
    xt_opt: list[torch.Tensor | None] = batch["x_teach_opt"]
    miss_idx = [i for i, t in enumerate(xs_opt) if t is None]
    x_miss = torch.stack([xt_opt[i] for i in miss_idx if xt_opt[i] is not None], dim=0).to(device, non_blocking=non_block)
    xs_miss = extract_teacher_trunk_feat(sam3, x_miss)
    merged: list[torch.Tensor] = []
    mi = 0
    for t in xs_opt:
        if t is None:
            merged.append(xs_miss[mi])
            mi += 1
        else:
            merged.append(t.to(device=device, dtype=xs_miss.dtype, non_blocking=non_block))
    return reconstruct_teacher_from_trunk_feat(sam3, torch.stack(merged, dim=0))


class _CacheBuildZipDataset(Dataset):
    """Rank-sharded image loader for `--build_teacher_cache`."""

    def __init__(self, items: list[tuple[str, str, str]], img_size: int = 896, teacher_resolution: int = 1008):
        self.items = items  # (zip_path, member, cache_key)
        self.img_size = int(img_size)
        self.teacher_resolution = int(teacher_resolution)
        self._zip_readers: dict[tuple[int, str], LazyZipReader] = {}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[str, torch.Tensor]:
        zp, member, key = self.items[idx]
        rk = (os.getpid(), zp)
        reader = self._zip_readers.get(rk)
        if reader is None:
            reader = LazyZipReader(zp)
            self._zip_readers[rk] = reader
        rgb = reader.read_rgb(member)
        lb_rgb, _, _ = letterbox_rgb(rgb, img_size=self.img_size)
        x_teach = preprocess_teacher_letterbox(lb_rgb, resolution=self.teacher_resolution)
        return key, x_teach


def _collate_cache_build(batch: list[tuple[str, torch.Tensor]]) -> tuple[list[str], torch.Tensor]:
    keys, x_t = zip(*batch)
    return list(keys), torch.stack(x_t, dim=0)


def select_unlabeled_images_with_cache(
    imgs: list[str],
    teacher_cache: TeacherTrunkCache | None = None,
    seed: int = 42,
    min_cached_pool: int = 128,
) -> list[str]:
    """Deterministically shuffle unlabeled `imgs`, prioritizing pre-cached entries when `teacher_cache` is active."""
    shuf = list(imgs)
    random.Random(seed).shuffle(shuf)
    if teacher_cache is None or not teacher_cache.enabled:
        return shuf
    cached = [p for p in shuf if teacher_cache.has(p)]
    if not cached:
        return shuf
    if len(cached) >= min_cached_pool:
        return cached
    cached_set = set(cached)
    return cached + [p for p in shuf if p not in cached_set]


def build_teacher_cache(
    args: argparse.Namespace,
    sam3: torch.nn.Module,
    proc,
    data_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """Precompute FP16 SAM 3 `xs[-1]` `(1024, 72, 72)` shards across `1..N` GPUs (resumable, Lustre-friendly)."""
    cache_dir = Path(args.teacher_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = TeacherTrunkCache(cache_dir)

    coco_zip = data_dir / "datasets" / "train2017.zip"
    rel_imgs = list_unlabeled_zip_images(coco_zip)
    random.Random(42).shuffle(rel_imgs)
    if args.cache_max_images > 0:
        rel_imgs = rel_imgs[: args.cache_max_images]

    all_items: list[tuple[str, str, str]] = []
    seen_keys: set[str] = set()
    for rel_p in rel_imgs:
        k = teacher_cache_key(rel_p)
        if k not in seen_keys and not existing.has(rel_p):
            seen_keys.add(k)
            all_items.append((str(coco_zip), rel_p, k))

    my_items = all_items[rank::world_size]
    teacher_res = int(getattr(proc, "resolution", 1008))
    shard_sz = max(1, int(args.cache_shard_size))
    manifest_p = cache_dir / f"manifest_r{rank:02d}.json"
    rank_entries: dict[str, list[str]] = {}
    if manifest_p.exists():
        prev = json.loads(manifest_p.read_text()).get("entries", {})
        rank_entries.update(prev)

    if my_items:
        ds = _CacheBuildZipDataset(my_items, img_size=args.img_size, teacher_resolution=teacher_res)
        loader = _make_dataloader(ds, batch_size=args.batch_size, num_workers=args.num_workers, device=device, collate_fn=_collate_cache_build)
        non_block = str(device).startswith("cuda")

        existing_shards = sorted(cache_dir.glob(f"shard_r{rank:02d}_*.zip"))
        shard_idx = len(existing_shards)
        cur_shard_name = f"shard_r{rank:02d}_{shard_idx:04d}.zip"
        cur_zf: zipfile.ZipFile | None = None
        cur_count = 0
        done_imgs = 0
        t0 = time.perf_counter()

        if rank == 0:
            print(
                f"[build_teacher_cache] Caching {len(all_items)} images across {world_size} GPU(s) "
                f"(bs={args.batch_size}, shard_size={shard_sz}) -> {cache_dir}",
                flush=True,
            )

        def _flush_manifest() -> None:
            tmp_p = cache_dir / f".manifest_r{rank:02d}.json.tmp"
            tmp_p.write_text(json.dumps({"entries": rank_entries}))
            tmp_p.replace(manifest_p)

        try:
            for keys, x_teach in loader:
                x_teach = x_teach.to(device, non_blocking=non_block)
                with torch.no_grad(), _amp_ctx(device, amp_dtype):
                    xs_last = extract_teacher_trunk_feat(sam3, x_teach).to(torch.float16).cpu().numpy()

                for bi, k in enumerate(keys):
                    if cur_zf is None or cur_count >= shard_sz:
                        if cur_zf is not None:
                            cur_zf.close()
                            _flush_manifest()
                            shard_idx += 1
                        cur_shard_name = f"shard_r{rank:02d}_{shard_idx:04d}.zip"
                        cur_zf = zipfile.ZipFile(cache_dir / cur_shard_name, "w", compression=zipfile.ZIP_STORED)
                        cur_count = 0
                    member_name = f"{k}.npy"
                    buf = io.BytesIO()
                    np.save(buf, xs_last[bi], allow_pickle=False)
                    cur_zf.writestr(member_name, buf.getvalue())
                    rank_entries[k] = [cur_shard_name, member_name]
                    cur_count += 1
                    done_imgs += 1

                if rank == 0 and (done_imgs % max(1, 20 * args.batch_size) == 0 or done_imgs == len(my_items)):
                    dt = max(1e-6, time.perf_counter() - t0)
                    print(
                        f"[build_teacher_cache] rank0 {done_imgs}/{len(my_items)} imgs ({done_imgs / dt:.1f} img/s)",
                        flush=True,
                    )
        finally:
            if cur_zf is not None:
                cur_zf.close()
            _flush_manifest()

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.barrier()

    if rank == 0:
        merged: dict[str, Any] = dict(existing.shard_map)
        for mp in sorted(cache_dir.glob("manifest_r*.json")):
            merged.update(json.loads(mp.read_text()).get("entries", {}))
        tmp_idx = cache_dir / ".index.json.tmp"
        tmp_idx.write_text(json.dumps({"entries": merged}))
        tmp_idx.replace(cache_dir / "index.json")
        print(f"[build_teacher_cache] Indexed {len(merged)} cached FP16 trunk features in {cache_dir / 'index.json'}", flush=True)


class _PIDSafeZipDataset(Dataset):
    """Base Dataset wrapping `LazyZipReader` (which maintains an isolated handle per worker PID)."""

    def __init__(self, zip_path: str | Path):
        self._reader = LazyZipReader(zip_path)

    def _get_reader(self) -> LazyZipReader:
        return self._reader


class PyramidZipDataset(_PIDSafeZipDataset):
    """Multi-worker CPU prefetch dataset for Phase 1 (`pyramid`) with rank-sharded deterministic indexing."""

    def __init__(
        self,
        zip_path: str | Path,
        imgs: list[str],
        steps: int,
        batch_size: int,
        img_size: int = 896,
        teacher_resolution: int = 1008,
        rank: int = 0,
        world_size: int = 1,
        teacher_cache_dir: str | Path = "",
    ):
        super().__init__(zip_path)
        self.imgs = imgs
        self.steps = int(steps)
        self.batch_size = int(batch_size)
        self.img_size = int(img_size)
        self.teacher_resolution = int(teacher_resolution)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.teacher_cache = TeacherTrunkCache(teacher_cache_dir)

    def __len__(self) -> int:
        return self.steps * self.batch_size

    def __getitem__(self, idx: int):
        step_idx, bi = divmod(idx, self.batch_size)
        global_idx = ((step_idx * self.world_size + self.rank) * self.batch_size + bi) % len(self.imgs)
        rel_p = self.imgs[global_idx]
        rgb = self._get_reader().read_rgb(rel_p)
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=self.img_size)
        xs_cached = self.teacher_cache.get(rel_p)
        if xs_cached is None:
            lb_rgb, _, _ = letterbox_rgb(rgb, img_size=self.img_size)
            x_teach: torch.Tensor | None = preprocess_teacher_letterbox(lb_rgb, resolution=self.teacher_resolution)
        else:
            x_teach = None
        hw56 = (max(2, round(nh / 16.0)), max(2, round(nw / 16.0)))
        hw112 = (max(2, round(nh / 8.0)), max(2, round(nw / 8.0)))
        hw224 = (max(2, round(nh / 4.0)), max(2, round(nw / 4.0)))
        return x_s, x_teach, xs_cached, hw56, hw112, hw224


def _collate_pyramid(batch: list[tuple[Any, ...]]) -> dict[str, Any]:
    x_s, x_teach, xs_cached, hw56, hw112, hw224 = zip(*batch)
    out: dict[str, Any] = {
        "x_s": torch.stack(x_s, dim=0),
        "xs_cached": list(xs_cached),
        "x_teach_opt": list(x_teach),
        "hw56": list(hw56),
        "hw112": list(hw112),
        "hw224": list(hw224),
    }
    if all(t is not None for t in x_teach):
        out["x_teach"] = torch.stack(x_teach, dim=0)
    return out


class GroundingZipDataset(_PIDSafeZipDataset):
    """Multi-worker CPU prefetch dataset for Phase 2 (`grounding`) over pre-sampled `(rel_path, phrases)` items."""

    def __init__(
        self,
        zip_path: str | Path,
        items: list[tuple[str, list[str]]],
        img_size: int = 896,
        teacher_resolution: int = 1008,
        teacher_cache_dir: str | Path = "",
    ):
        super().__init__(zip_path)
        self.items = items
        self.img_size = int(img_size)
        self.teacher_resolution = int(teacher_resolution)
        self.teacher_cache = TeacherTrunkCache(teacher_cache_dir)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        rel_p, cand_p = self.items[idx]
        rgb = self._get_reader().read_rgb(rel_p)
        x_s, (nh, nw), _ = preprocess_letterbox(rgb, img_size=self.img_size)
        xs_cached = self.teacher_cache.get(rel_p)
        if xs_cached is None:
            lb_rgb, _, _ = letterbox_rgb(rgb, img_size=self.img_size)
            x_teach: torch.Tensor | None = preprocess_teacher_letterbox(lb_rgb, resolution=self.teacher_resolution)
        else:
            x_teach = None
        hw56 = (max(2, round(nh / 16.0)), max(2, round(nw / 16.0)))
        hw112 = (max(2, round(nh / 8.0)), max(2, round(nw / 8.0)))
        hw224 = (max(2, round(nh / 4.0)), max(2, round(nw / 4.0)))
        return x_s, x_teach, xs_cached, hw56, hw112, hw224, cand_p


def _collate_grounding(batch: list[tuple[Any, ...]]) -> dict[str, Any]:
    x_s, x_teach, xs_cached, hw56, hw112, hw224, cand_ps = zip(*batch)
    out: dict[str, Any] = {
        "x_s": torch.stack(x_s, dim=0),
        "xs_cached": list(xs_cached),
        "x_teach_opt": list(x_teach),
        "hw56": list(hw56),
        "hw112": list(hw112),
        "hw224": list(hw224),
        "cand_ps": [list(cp) for cp in cand_ps],
    }
    if all(t is not None for t in x_teach):
        out["x_teach"] = torch.stack(x_teach, dim=0)
    return out


def _make_dataloader(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    device: str,
    collate_fn,
) -> DataLoader:
    nw = max(0, int(num_workers))
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": False,
        "drop_last": False,
        "num_workers": nw,
        "pin_memory": str(device).startswith("cuda"),
        "collate_fn": collate_fn,
    }
    if nw > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def valid_feature_kd_loss(
    s_map: torch.Tensor,
    t_map: torch.Tensor,
    valid_hw: list[tuple[int, int]] | None = None,
    raw_weight: float = 0.5,
    pad_weight: float = 0.25,
) -> torch.Tensor:
    """Vectorized masked LN-MSE + Cosine + Raw MSE + `0.5x` Spatial Grad KD with configurable `pad_weight`.

    Use `pad_weight=0.25` on global-attention maps (`fpn2`, `s_fused`, `emb2`) so letterbox border tokens stay
    anchored to the teacher (preventing frozen DETR attention poisoning when `use_padding_mask=False`), and
    `pad_weight=0.10` on conv pyramid maps (`fpn1`, `fpn0`, `hr1`, `hr0`) for clean GroupNorm border statistics.
    """
    b, c_dim, h, w = s_map.shape
    s_f = s_map.float()
    t_res = F.interpolate(t_map.float(), size=(h, w), mode="bilinear", align_corners=False)

    if valid_hw is not None:
        w_mask = torch.full((b, h, w, 1), float(pad_weight), device=s_map.device, dtype=torch.float32)
        for bi, (vh, vw) in enumerate(valid_hw):
            vh_c = max(1, min(h, int(vh)))
            vw_c = max(1, min(w, int(vw)))
            w_mask[bi, :vh_c, :vw_c, :] = 1.0
    else:
        w_mask = torch.ones((b, h, w, 1), device=s_map.device, dtype=torch.float32)

    w_pix = w_mask.sum().clamp(min=1e-6)
    w_elem = w_pix * float(c_dim)

    s_bhwc = s_f.permute(0, 2, 3, 1)
    t_bhwc = t_res.permute(0, 2, 3, 1)

    cos_map = 1.0 - F.cosine_similarity(s_bhwc, t_bhwc, dim=-1, eps=1e-6)
    cos = (cos_map * w_mask.squeeze(-1)).sum() / w_pix
    raw_mse = (((s_bhwc - t_bhwc) ** 2) * w_mask).sum() / w_elem

    s_ln = F.layer_norm(s_bhwc, (c_dim,))
    t_ln = F.layer_norm(t_bhwc, (c_dim,))
    ln_mse = (((s_ln - t_ln) ** 2) * w_mask).sum() / w_elem

    if w > 1:
        gx_s = s_ln[:, :, 1:, :] - s_ln[:, :, :-1, :]
        gx_t = t_ln[:, :, 1:, :] - t_ln[:, :, :-1, :]
        wx = w_mask[:, :, 1:, :]
        grad_x = (((gx_s - gx_t) ** 2) * wx).sum() / (wx.sum().clamp(min=1e-6) * float(c_dim))
    else:
        grad_x = torch.tensor(0.0, device=s_map.device)

    if h > 1:
        gy_s = s_ln[:, 1:, :, :] - s_ln[:, :-1, :, :]
        gy_t = t_ln[:, 1:, :, :] - t_ln[:, :-1, :, :]
        wy = w_mask[:, 1:, :, :]
        grad_y = (((gy_s - gy_t) ** 2) * wy).sum() / (wy.sum().clamp(min=1e-6) * float(c_dim))
    else:
        grad_y = torch.tensor(0.0, device=s_map.device)

    return ln_mse + 0.35 * cos + raw_weight * raw_mse + 0.5 * (grad_x + grad_y)


def valid_raw_embed_loss(
    s_emb: torch.Tensor,
    t_emb: torch.Tensor,
    valid_hw: list[tuple[int, int]],
) -> torch.Tensor:
    """Raw scale+direction KD on `256`-ch `instance_embeds` (`q · instance_embeds` requires exact unnormalized scale & offset)."""
    b, _, h, w = s_emb.shape
    t_res = F.interpolate(t_emb.float(), size=(h, w), mode="bilinear", align_corners=False)
    total = torch.tensor(0.0, device=s_emb.device)
    for bi in range(b):
        vh = max(2, min(h, int(valid_hw[bi][0])))
        vw = max(2, min(w, int(valid_hw[bi][1])))
        sv = s_emb[bi, :, :vh, :vw].float()
        tv = t_res[bi, :, :vh, :vw]
        cos = 1.0 - F.cosine_similarity(sv, tv, dim=0, eps=1e-6).mean()
        total = total + (F.mse_loss(sv, tv) + 0.25 * cos)
    return total / float(max(1, b))


def forward_seg_with_embeds(
    seg_head: torch.nn.Module,
    backbone_feats: list[torch.Tensor],
    obj_queries: torch.Tensor,
    image_ids: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    prompt: torch.Tensor,
    prompt_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Run `UniversalSegmentationHead` and also return intermediate `256`-ch `instance_embeds`."""
    ehs = encoder_hidden_states
    if seg_head.cross_attend_prompt is not None:
        tgt2 = seg_head.cross_attn_norm(ehs)
        tgt2 = seg_head.cross_attend_prompt(query=tgt2, key=prompt, value=prompt, key_padding_mask=prompt_mask)[0]
        ehs = tgt2 + ehs
    pixel_embed = seg_head._embed_pixels(backbone_feats=backbone_feats, image_ids=image_ids, encoder_hidden_states=ehs)
    inst_emb = seg_head.instance_seg_head(pixel_embed)
    mask_pred = seg_head.mask_predictor(obj_queries, inst_emb) if seg_head.aux_masks else seg_head.mask_predictor(obj_queries[-1], inst_emb)
    return {
        "pred_masks": mask_pred,
        "semantic_seg": seg_head.semantic_seg_head(pixel_embed),
        "instance_embeds": inst_emb,
    }


def _infer_text_ckpt_arch(text_ckpt: str | Path) -> tuple[int, int, int]:
    """Infer `(text_rank, text_layers, text_loops)` from a standalone SVD text checkpoint."""
    p = Path(text_ckpt)
    if not p.is_file():
        return 192, 12, 1
    raw = torch.load(str(p), map_location="cpu", weights_only=True)
    sd = raw.get("state_dict", raw) if isinstance(raw, dict) else {}
    rank = int(sd["emb_u.weight"].shape[1]) if "emb_u.weight" in sd else 192
    layer_ids = [int(k.split(".")[2]) for k in sd if k.startswith("transformer.resblocks.") and k.split(".")[2].isdigit()]
    layers = (max(layer_ids) + 1) if layer_ids else 12
    loops = int(sd["loop_embed"].shape[0]) if ("loop_embed" in sd and sd["loop_embed"].ndim >= 1) else 1
    return rank, layers, loops


def copy_sam3_pretrained_heads(
    model: SAM3StudentModel,
    sam3: torch.nn.Module,
    text_ckpt: str | Path,
    args: argparse.Namespace | None = None,
) -> None:
    """Populate `grounding_head` (including `UniversalSegmentationHead`), interactive heads, and compact text tower."""
    gh = model.grounding_head
    gh_tr_sd = gh.transformer.state_dict()
    gh.transformer.load_state_dict({k: v for k, v in sam3.transformer.state_dict().items() if k in gh_tr_sd}, strict=True)
    gh.dot_prod_scoring.load_state_dict(sam3.dot_prod_scoring.state_dict(), strict=True)
    geo_sd = {k: v for k, v in sam3.geometry_encoder.state_dict().items() if not k.startswith("mask_encoder.")}
    gh.geometry_encoder.load_state_dict(geo_sd, strict=True)
    gh.segmentation_head.load_state_dict(sam3.segmentation_head.state_dict(), strict=True)

    model.prompt_encoder.load_state_dict(sam3.inst_interactive_predictor.model.sam_prompt_encoder.state_dict(), strict=True)
    model.mask_decoder.load_state_dict(sam3.inst_interactive_predictor.model.sam_mask_decoder.state_dict(), strict=True)
    model.prompt_encoder.image_embedding_size = (model.grid_size, model.grid_size)
    model.prompt_encoder.input_image_size = (model.img_size, model.img_size)
    model.prompt_encoder.mask_input_size = (4 * model.grid_size, 4 * model.grid_size)
    dms = bool(getattr(args, "dynamic_multimask_stability", False))
    model.dynamic_multimask_stability = dms
    model.mask_decoder.dynamic_multimask_via_stability = dms

    raw_txt = torch.load(str(text_ckpt), map_location="cpu", weights_only=True)
    txt_sd = raw_txt.get("state_dict", raw_txt) if isinstance(raw_txt, dict) and "state_dict" in raw_txt else raw_txt
    model.text_encoder.load_state_dict(txt_sd, strict=True)


def enable_frozen_detr_act_ckpt(gh: torch.nn.Module) -> None:
    """Enable SAM 3's built-in encoder/decoder activation checkpointing (`7x` lower VRAM) while keeping
    weights frozen, all Dropout rates `0.0`, and `dac = False` (no 400-query O2M duplication).
    """
    for p in gh.transformer.parameters():
        p.requires_grad_(False)
    for m in gh.transformer.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
        if hasattr(m, "dropout") and isinstance(getattr(m, "dropout"), float):
            m.dropout = 0.0
    gh.transformer.decoder.dac = False
    gh.transformer.train()


def init_vision_trunk(model: SAM3StudentModel, data_dir: Path, warmstart_v2_ckpt: str = "") -> None:
    """Initialize `VisionTrunk` from `v2` warmstart (optional), `efficientvit_sam_l1.pt`, or `convnext_base_w_laion2b.pt`."""
    if warmstart_v2_ckpt and Path(warmstart_v2_ckpt).exists():
        ck_raw = torch.load(warmstart_v2_ckpt, map_location="cpu", weights_only=False)
        ck_v2 = ck_raw["state_dict"]
        body_sd = {k[len("image_encoder.backbone."):]: v for k, v in ck_v2.items() if k.startswith("image_encoder.backbone.")}
        model.trunk.body.load_state_dict(body_sd, strict=True)
        cur_neck_sd = model.neck.state_dict()
        neck_sd = {
            k[len("neck."):]: v
            for k, v in ck_v2.items()
            if k.startswith("neck.")
            and k[len("neck."):] in cur_neck_sd
            and tuple(v.shape) == tuple(cur_neck_sd[k[len("neck."):]].shape)
        }
        model.neck.load_state_dict(neck_sd, strict=False)
        pe_sd = {k[len("prompt_encoder."):]: v for k, v in ck_v2.items() if k.startswith("prompt_encoder.")}
        md_sd = {k[len("mask_decoder."):]: v for k, v in ck_v2.items() if k.startswith("mask_decoder.")}
        if pe_sd and md_sd:
            model.prompt_encoder.load_state_dict(pe_sd, strict=True)
            model.mask_decoder.load_state_dict(md_sd, strict=True)
            model.prompt_encoder.image_embedding_size = (model.grid_size, model.grid_size)
            model.prompt_encoder.input_image_size = (model.img_size, model.img_size)
            model.prompt_encoder.mask_input_size = (4 * model.grid_size, 4 * model.grid_size)
            dms = bool(ck_raw.get("dynamic_multimask_stability", False))
            model.dynamic_multimask_stability = dms
            model.mask_decoder.dynamic_multimask_via_stability = dms
        print(f"Warm-started VisionTrunk + neck ({len(neck_sd)} tensors) + interactive decoder from {warmstart_v2_ckpt}", flush=True)
        return

    if model.backbone_name == "efficientvit_l1":
        raw = torch.load(data_dir / "checkpoints" / "efficientvit_sam_l1.pt", map_location="cpu", weights_only=False)
        sd = raw.get("state_dict", raw)
        body_sd = {k[len("image_encoder.backbone."):]: v for k, v in sd.items() if k.startswith("image_encoder.backbone.")}
        model.trunk.body.load_state_dict(body_sd, strict=True)
        print("Initialized EfficientViT-L1 trunk from efficientvit_sam_l1.pt", flush=True)
    elif model.backbone_name == "convnext_base_w":
        cn_path = data_dir / "checkpoints" / "convnext_base_w_laion2b.pt"
        if not cn_path.exists():
            raise FileNotFoundError(f"Missing cached OpenCLIP ConvNeXt trunk: {cn_path}")
        sd = torch.load(cn_path, map_location="cpu", weights_only=False)
        model.trunk.body.load_state_dict(sd, strict=True)
        print(f"Initialized OpenCLIP ConvNeXt-Base trunk from {cn_path}", flush=True)


class _BNCalibZipDataset(_PIDSafeZipDataset):
    """Lightweight student-only `(x_s)` dataset for post-training exact cumulative `BatchNorm` recalibration."""

    def __init__(self, zip_path: str | Path, imgs: list[str], img_size: int = 896):
        super().__init__(zip_path)
        self.imgs = imgs
        self.img_size = int(img_size)

    def __len__(self) -> int:
        return len(self.imgs)

    def __getitem__(self, idx: int) -> torch.Tensor:
        rgb = self._get_reader().read_rgb(self.imgs[idx % len(self.imgs)])
        x_s, _, _ = preprocess_letterbox(rgb, img_size=self.img_size)
        return x_s


def _extract_student_batch_tensor(batch: Any) -> torch.Tensor:
    if isinstance(batch, torch.Tensor):
        return batch
    if isinstance(batch, dict):
        return batch["x_s"] if "x_s" in batch else next(v for v in batch.values() if isinstance(v, torch.Tensor))
    if isinstance(batch, tuple | list):
        return batch[0]
    raise TypeError(f"Unsupported batch type for BN recalibration: {type(batch)!r}")


def recalibrate_bn_stats(
    model: torch.nn.Module,
    loader: Any,
    device: str,
    max_batches: int = 32,
) -> int:
    """Recompute exact cumulative (`momentum=None`) `BatchNorm` running stats in FP32 and sync across DDP ranks."""
    target = getattr(model, "trunk", model)
    bn_mods = [
        m for m in target.modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.track_running_stats
    ]
    if not bn_mods or max_batches <= 0:
        return 0

    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if is_dist else 0
    n_seen = 0

    if rank == 0:
        was_training = {m: m.training for m in target.modules()}
        had_freeze = hasattr(target, "_freeze_bn")
        prev_freeze = bool(getattr(target, "_freeze_bn", False))
        orig_momenta = {m: m.momentum for m in bn_mods}
        saved_stats = [
            (
                m.running_mean.detach().clone() if m.running_mean is not None else None,
                m.running_var.detach().clone() if m.running_var is not None else None,
                m.num_batches_tracked.detach().clone() if m.num_batches_tracked is not None else None,
            )
            for m in bn_mods
        ]
        try:
            if had_freeze:
                target._freeze_bn = False
            # Keep non-BN layers (e.g. DropPath / Dropout) in eval mode while enabling exact cumulative BN updates
            target.eval()
            for m in bn_mods:
                m.reset_running_stats()
                m.momentum = None
                m.train(True)

            with torch.no_grad(), _fp32_ctx(device):
                for bi, batch in enumerate(loader):
                    if bi >= max_batches:
                        break
                    x = _extract_student_batch_tensor(batch).to(device).float()
                    target(x)
                    n_seen += 1

            if n_seen == 0:
                for m, (rm, rv, nbt) in zip(bn_mods, saved_stats):
                    if rm is not None and m.running_mean is not None:
                        m.running_mean.copy_(rm)
                    if rv is not None and m.running_var is not None:
                        m.running_var.copy_(rv)
                    if nbt is not None and m.num_batches_tracked is not None:
                        m.num_batches_tracked.copy_(nbt)
        finally:
            for m, mom in orig_momenta.items():
                m.momentum = mom
            for m, mode in was_training.items():
                torch.nn.Module.train(m, mode)
            if had_freeze:
                target._freeze_bn = prev_freeze

    if is_dist:
        cnt_t = torch.tensor([n_seen], dtype=torch.int32, device=device)
        dist.broadcast(cnt_t, src=0)
        n_seen = int(cnt_t.item())
        for m in bn_mods:
            for buf in (m.running_mean, m.running_var, m.num_batches_tracked):
                if buf is not None:
                    if buf.device != torch.device(device):
                        tmp = buf.data.to(device)
                        dist.broadcast(tmp, src=0)
                        buf.data.copy_(tmp.to(buf.device))
                    else:
                        dist.broadcast(buf.data, src=0)
    return n_seen


def save_student_ckpt(model: SAM3StudentModel, out_path: str | Path, extra_meta: dict | None = None) -> None:
    bf16_sd = {
        k: (v.detach().to(torch.bfloat16).cpu() if (v.is_floating_point() and v.ndim >= 2) else v.detach().cpu())
        for k, v in model.state_dict().items()
    }
    tr = getattr(getattr(model, "grounding_head", None), "transformer", None)
    enc_l = getattr(getattr(tr, "encoder", None), "layers", None)
    dec_l = getattr(getattr(tr, "decoder", None), "layers", None)
    te = getattr(model, "text_encoder", None)
    te_res = getattr(getattr(te, "transformer", None), "resblocks", None)

    num_enc_layers = (
        len(enc_l)
        if isinstance(enc_l, (list, tuple, torch.nn.ModuleList))
        else int(getattr(model, "num_enc_layers", 6))
    )
    num_dec_layers = (
        len(dec_l)
        if isinstance(dec_l, (list, tuple, torch.nn.ModuleList))
        else int(getattr(model, "num_dec_layers", 6))
    )
    text_rank = int(getattr(te, "rank", getattr(model, "text_rank", 192)))
    text_layers = (
        len(te_res)
        if isinstance(te_res, (list, tuple, torch.nn.ModuleList))
        else int(getattr(te, "num_layers", getattr(model, "text_layers", 12)))
    )
    text_loops = int(getattr(te, "num_loops", getattr(model, "text_loops", 1)))

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "SAM3StudentModel",
        "backbone_name": model.backbone_name,
        "neck_variant": getattr(model, "neck_variant", "dual"),
        "img_size": int(model.img_size),
        "num_enc_layers": num_enc_layers,
        "num_dec_layers": num_dec_layers,
        "text_rank": text_rank,
        "text_layers": text_layers,
        "text_loops": text_loops,
        "use_padding_mask": bool(model.use_padding_mask),
        "dynamic_multimask_stability": bool(getattr(model, "dynamic_multimask_stability", False)),
        "state_dict": bf16_sd,
    }
    if extra_meta:
        payload.update(extra_meta)
    torch.save(payload, p)
    print(f"Saved BF16 student checkpoint to {p}", flush=True)


def _get_seg_cal_neck_modules(model: SAM3StudentModel, args: argparse.Namespace) -> list[torch.nn.Module]:
    """Select trainable high-res neck modules for `--only_seg_head` / `--only_concept_highres`.

    When `neck_variant == "shared_lite"` and `--warmstart_v2_ckpt` is set, use `concept_proj_modules()`
    (`[cfpn1_proj, cfpn0_proj]`, 99.3K params) so the `v2`-trained shared interactive stem stays 100% locked.
    """
    if getattr(model, "neck_variant", "dual") == "shared_lite" and bool(getattr(args, "warmstart_v2_ckpt", "")):
        return list(model.neck.concept_proj_modules())
    return list(model.neck.concept_highres_modules())


def _get_interactive_modules(model: SAM3StudentModel) -> list[torch.nn.Module]:
    """Return interactive-only trainable modules (`0.00%` grounding drift) for both `dual` and `shared_lite` necks."""
    return [*model.neck.interactive_modules(), model.prompt_encoder, model.mask_decoder]


def get_readout_modules(model: SAM3StudentModel) -> list[torch.nn.Module]:
    """Return DETR presence + dot-product readout modules (`~1.31M` params) for `--tune_readout`."""
    gh = model.grounding_head
    dec = gh.transformer.decoder
    return [
        m
        for m in (
            getattr(dec, "presence_token", None),
            getattr(dec, "presence_token_out_norm", None),
            getattr(dec, "presence_token_head", None),
            getattr(gh, "dot_prod_scoring", None),
        )
        if m is not None
    ]


def setup_readout_tuning(model: SAM3StudentModel) -> tuple[list[torch.nn.Parameter], list[torch.Tensor]]:
    """Unfreeze DETR readout modules (`0.0` dropout) and snapshot `theta_init` for L2 anchor regularization."""
    readout_params: list[torch.nn.Parameter] = []
    seen_ids: set[int] = set()
    for mod in get_readout_modules(model):
        for sub in mod.modules():
            if isinstance(sub, torch.nn.Dropout):
                sub.p = 0.0
        for p in mod.parameters():
            if id(p) not in seen_ids:
                seen_ids.add(id(p))
                p.requires_grad_(True)
                readout_params.append(p)
    theta_init = [p.detach().float().clone() for p in readout_params]
    return readout_params, theta_init


def compute_readout_anchor_loss(
    readout_params: list[torch.nn.Parameter],
    theta_init: list[torch.Tensor],
    anchor_w: float = 100.0,
) -> torch.Tensor:
    """Compute `anchor_w * mean((theta - theta_init)**2)` over all tuned readout parameters."""
    if not readout_params or anchor_w <= 0.0:
        dev = readout_params[0].device if readout_params else "cpu"
        return torch.tensor(0.0, device=dev)
    sq_sum = torch.tensor(0.0, device=readout_params[0].device, dtype=torch.float32)
    n_elem = 0
    for p, p0 in zip(readout_params, theta_init):
        ref = p0 if p0.device == p.device else p0.to(device=p.device, dtype=torch.float32)
        sq_sum = sq_sum + (p.float() - ref).pow(2).sum()
        n_elem += p.numel()
    return float(anchor_w) * (sq_sum / float(max(1, n_elem)))


def logit_kd_bce(z_s: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
    """50/50 combination of exact probability BCE (`T=1`) and dark-knowledge softened logit BCE (`T=2`)."""
    l1 = F.binary_cross_entropy_with_logits(z_s, torch.sigmoid(z_t))
    l2 = 4.0 * F.binary_cross_entropy_with_logits(0.5 * z_s, torch.sigmoid(0.5 * z_t))
    return 0.5 * (l1 + l2)


def _giou_matrix_np(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """Exact numpy equivalent of `generalized_box_iou(b1, b2)` for `(Q, 4)` vs `(K, 4)` xyxy boxes."""
    lt = np.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = np.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = np.maximum(rb - lt, 0.0)
    inter = wh[..., 0] * wh[..., 1]
    a1 = np.maximum(b1[:, 2] - b1[:, 0], 0.0) * np.maximum(b1[:, 3] - b1[:, 1], 0.0)
    a2 = np.maximum(b2[:, 2] - b2[:, 0], 0.0) * np.maximum(b2[:, 3] - b2[:, 1], 0.0)
    union = a1[:, None] + a2[None, :] - inter
    iou = inter / np.maximum(union, 1e-7)
    enc_lt = np.minimum(b1[:, None, :2], b2[None, :, :2])
    enc_rb = np.maximum(b1[:, None, 2:], b2[None, :, 2:])
    enc_wh = np.maximum(enc_rb - enc_lt, 0.0)
    enc_area = enc_wh[..., 0] * enc_wh[..., 1]
    return iou - (enc_area - union) / np.maximum(enc_area, 1e-7)


def smooth_grounding_loss(
    z_pres_s: torch.Tensor,
    z_cond_s: torch.Tensor,
    box_s: torch.Tensor,
    hs_s: torch.Tensor,
    z_pres_t: torch.Tensor,
    z_cond_t: torch.Tensor,
    box_t: torch.Tensor,
    hs_t: torch.Tensor,
    precomputed: dict[str, Any] | None = None,
    return_tensor_score: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None, float | torch.Tensor, str]:
    """Cliff-free factorized grounding KD returning `(loss, (s_idx, t_matched, w_norm, pair_iou) | None, max_joint_s, tag)`.

    When `precomputed` is provided (from `batch_smooth_grounding_loss`), runs with zero per-prompt
    CUDA-to-CPU sync stalls (`cand`, Hungarian matching, `w_gate`, `pair_iou`, and branchless `neg_mask` all sync-free).
    """
    from sam3.model.box_ops import generalized_box_iou

    l_pres = 2.0 * logit_kd_bce(z_pres_s, z_pres_t)
    pres_s = z_pres_s.sigmoid()
    cond_s = z_cond_s.sigmoid()
    joint_s = (pres_s * cond_s).clamp(1e-5, 1.0 - 1e-5)

    pres_t = z_pres_t.sigmoid()
    cond_t = z_cond_t.sigmoid()
    joint_t = pres_t * cond_t

    if precomputed is not None:
        tag = precomputed["tag"]
        if tag in ("pos", "soft_pos"):
            cand = torch.as_tensor(precomputed["cand"], device=box_s.device, dtype=torch.long)
            s_idx = torch.as_tensor(precomputed["row_ind"], device=box_s.device, dtype=torch.long)
            t_idx = torch.as_tensor(precomputed["col_ind"], device=box_s.device, dtype=torch.long)
            w_gate: float | torch.Tensor = precomputed["w_gate"]
            tb = box_t[cand]
            ztc = z_cond_t[cand]
        else:
            cand = None
            s_idx = None
            t_idx = None
            w_gate = 0.0
    else:
        cand = torch.nonzero(joint_t > 0.12, as_tuple=False).squeeze(-1)
        if cand.numel() > 32:
            cand = cand[torch.topk(joint_t[cand], k=32).indices]
        pres_t_val = float(pres_t.item())
        if cand.numel() > 0 and pres_t_val > 0.12:
            tb = box_t[cand]
            tc = cond_t[cand]
            ztc = z_cond_t[cand]
            with torch.no_grad():
                cost_l1 = torch.cdist(box_s, tb, p=1)
                cost_giou = -generalized_box_iou(box_s, tb)
                cost_cls = (cond_s.unsqueeze(1) - tc.unsqueeze(0)).abs()
                row_ind, col_ind = linear_sum_assignment((2.0 * cost_l1 + cost_giou + cost_cls).cpu().numpy())
            s_idx = torch.as_tensor(row_ind, device=box_s.device, dtype=torch.long)
            t_idx = torch.as_tensor(col_ind, device=box_s.device, dtype=torch.long)
            w_gate = float(joint_t[cand].max().clamp(0.10, 1.0).item())
            tag = "pos" if w_gate >= 0.30 else "soft_pos"
        elif pres_t_val < 0.12:
            tag = "neg"
            s_idx = None
            t_idx = None
            w_gate = 0.0
        else:
            tag = "ambig"
            s_idx = None
            t_idx = None
            w_gate = 0.0

    if tag in ("pos", "soft_pos") and cand is not None and s_idx is not None and t_idx is not None:
        w_pair = joint_t[cand][t_idx].clamp(0.05, 1.0)
        w_norm = w_pair / w_pair.sum().clamp(min=1e-5)

        l_l1 = ((box_s[s_idx] - tb[t_idx]).abs().sum(dim=-1) * w_norm).sum()
        giou_diag = torch.diag(generalized_box_iou(box_s[s_idx], tb[t_idx]))
        l_giou = ((1.0 - giou_diag) * w_norm).sum()

        # Branchless matched pair IoU + GPU negative suppression (zero `.any()` / `nonzero()` CUDA syncs):
        # Gate positive score KD on matched `pair_iou >= 0.25` (with graceful fallback when all pairs `< 0.25`),
        # and suppress unmatched student queries except those overlapping (`IoU > 0.5`) an unmatched soft teacher box.
        with torch.no_grad():
            bs_m, bt_m = box_s[s_idx], tb[t_idx]
            p_lt = torch.maximum(bs_m[:, :2], bt_m[:, :2])
            p_rb = torch.minimum(bs_m[:, 2:], bt_m[:, 2:])
            p_wh = (p_rb - p_lt).clamp(min=0.0)
            p_inter = p_wh[:, 0] * p_wh[:, 1]
            pa_s = (bs_m[:, 2] - bs_m[:, 0]).clamp(min=0.0) * (bs_m[:, 3] - bs_m[:, 1]).clamp(min=0.0)
            pa_t = (bt_m[:, 2] - bt_m[:, 0]).clamp(min=0.0) * (bt_m[:, 3] - bt_m[:, 1]).clamp(min=0.0)
            pair_iou = p_inter / (pa_s + pa_t - p_inter).clamp(min=1e-6)

            iou_keep = (pair_iou >= 0.25).float()
            w_pos_raw = w_pair * iou_keep
            has_valid_iou = (iou_keep.sum() > 0.5).float()
            w_pos_eff = has_valid_iou * (w_pos_raw / w_pos_raw.sum().clamp(min=1e-5)) + (1.0 - has_valid_iou) * (w_norm * 0.25)

            neg_mask = torch.ones(cond_s.shape[0], dtype=torch.bool, device=box_s.device)
            neg_mask[s_idx] = False
            in_cand = torch.zeros(joint_t.shape[0], dtype=torch.bool, device=box_s.device)
            in_cand[cand] = True
            soft_t = ((joint_t >= 0.05) | (cond_t >= 0.15)) & (~in_cand)
            inter_lt = torch.maximum(box_s[:, None, :2], box_t[None, :, :2])
            inter_rb = torch.minimum(box_s[:, None, 2:], box_t[None, :, 2:])
            inter_wh = (inter_rb - inter_lt).clamp(min=0.0)
            inter = inter_wh[..., 0] * inter_wh[..., 1]
            a1 = (box_s[:, 2] - box_s[:, 0]).clamp(min=0.0) * (box_s[:, 3] - box_s[:, 1]).clamp(min=0.0)
            a2 = (box_t[:, 2] - box_t[:, 0]).clamp(min=0.0) * (box_t[:, 3] - box_t[:, 1]).clamp(min=0.0)
            iou_mat = inter / (a1[:, None] + a2[None, :] - inter).clamp(min=1e-6)
            max_soft_iou = (iou_mat * soft_t.unsqueeze(0).float()).max(dim=1).values
            neg_mask = neg_mask & (max_soft_iou <= 0.5)

        # Per-matched-query conditional logit KD (T=1 + T=2), gated on `pair_iou >= 0.25`
        zs_m, zt_m = z_cond_s[s_idx], ztc[t_idx]
        lp_vec = 0.5 * (
            F.binary_cross_entropy_with_logits(zs_m, torch.sigmoid(zt_m), reduction="none")
            + 4.0 * F.binary_cross_entropy_with_logits(0.5 * zs_m, torch.sigmoid(0.5 * zt_m), reduction="none")
        )
        l_pos = (lp_vec * w_pos_eff).sum()

        l_neg = (((cond_s ** 2) * F.softplus(z_cond_s)) * neg_mask.float()).sum() / float(max(4, s_idx.numel()))

        t_matched = cand[t_idx]
        if hs_s.ndim == 3 and hs_t.ndim == 3:
            l_q = ((hs_s[:, s_idx] - hs_t[:, t_matched]).pow(2).mean(dim=(0, -1)) * w_norm).sum()
        else:
            l_q = ((hs_s[s_idx] - hs_t[t_matched]).pow(2).mean(dim=-1) * w_norm).sum()
        l_obj = 2.0 * l_l1 + 1.0 * l_giou + 1.5 * l_pos + 0.5 * l_neg + 0.5 * l_q
        score_out: float | torch.Tensor = joint_s[s_idx].max().detach() if return_tensor_score else float(joint_s[s_idx].max().item())
        return l_pres + w_gate * l_obj, (s_idx, t_matched, w_norm, pair_iou), score_out, tag

    if tag == "neg":
        top5_js = (cond_s.detach() * pres_s).clamp(1e-5, 1.0 - 1e-5).topk(5).values
        top5_jt = joint_t.topk(5).values.clamp(1e-5, 1.0 - 1e-5)
        l_fp = 0.6 * F.binary_cross_entropy(top5_js, top5_jt)
        score_out = joint_s.max().detach() if return_tensor_score else float(joint_s.max().item())
        return l_pres + l_fp, None, score_out, "neg"

    score_out = joint_s.max().detach() if return_tensor_score else float(joint_s.max().item())
    return l_pres, None, score_out, "ambig"


def batch_smooth_grounding_loss(
    z_pres_s: torch.Tensor,
    z_cond_s: torch.Tensor,
    bx_s: torch.Tensor,
    hs_s_top2: torch.Tensor,
    z_pres_t: torch.Tensor,
    z_cond_t: torch.Tensor,
    bx_t: torch.Tensor,
    hs_t_top2: torch.Tensor,
) -> tuple[
    torch.Tensor,
    dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    list[torch.Tensor],
    list[torch.Tensor],
]:
    """Batched grounding KD over all `n_tot` prompts with ONE packed D2H transfer and zero per-prompt CUDA syncs."""
    n_tot = int(z_pres_s.shape[0])
    q_dim = int(bx_s.shape[1])

    with torch.no_grad():
        pres_t_all = z_pres_t.sigmoid()
        cond_t_all = z_cond_t.sigmoid()
        joint_t_all = pres_t_all.unsqueeze(1) * cond_t_all
        cond_s_all = z_cond_s.sigmoid()
        # Single packed D2H transfer across all n_tot prompts (bx_s[0:4], bx_t[4:8], cond_s[8], cond_t[9], joint_t[10], pres_t[11])
        pack = torch.cat(
            [
                bx_s,
                bx_t,
                cond_s_all.unsqueeze(-1),
                cond_t_all.unsqueeze(-1),
                joint_t_all.unsqueeze(-1),
                pres_t_all.view(n_tot, 1, 1).expand(n_tot, q_dim, 1),
            ],
            dim=-1,
        ).detach().cpu().numpy()

    pre_list: list[dict[str, Any]] = []
    for qi in range(n_tot):
        p_q = pack[qi]
        pres_t_val = float(p_q[0, 11])
        jt = p_q[:, 10]
        cand = np.flatnonzero(jt > 0.12)
        if cand.size > 32:
            top_ord = np.argpartition(-jt[cand], 32)[:32]
            top_ord = top_ord[np.argsort(-jt[cand[top_ord]])]
            cand = cand[top_ord]
        if cand.size > 0 and pres_t_val > 0.12:
            bs_np = p_q[:, 0:4]
            tb_np = p_q[cand, 4:8]
            cs_np = p_q[:, 8]
            tc_np = p_q[cand, 9]
            cost_l1 = np.abs(bs_np[:, None, :] - tb_np[None, :, :]).sum(axis=-1)
            cost_giou = -_giou_matrix_np(bs_np, tb_np)
            cost_cls = np.abs(cs_np[:, None] - tc_np[None, :])
            row_ind, col_ind = linear_sum_assignment(2.0 * cost_l1 + cost_giou + cost_cls)
            w_gate = float(np.clip(jt[cand].max(), 0.10, 1.0))
            tag = "pos" if w_gate >= 0.30 else "soft_pos"
            pre_list.append(
                {
                    "tag": tag,
                    "cand": cand,
                    "row_ind": row_ind,
                    "col_ind": col_ind,
                    "w_gate": w_gate,
                }
            )
        elif pres_t_val < 0.12:
            pre_list.append({"tag": "neg"})
        else:
            pre_list.append({"tag": "ambig"})

    l_grd = torch.tensor(0.0, device=bx_s.device)
    match_by_q: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    pos_scores: list[torch.Tensor] = []
    neg_scores: list[torch.Tensor] = []
    for qi in range(n_tot):
        lq, m_tup, mp_t, tag = smooth_grounding_loss(
            z_pres_s[qi], z_cond_s[qi], bx_s[qi], hs_s_top2[:, qi],
            z_pres_t[qi], z_cond_t[qi], bx_t[qi], hs_t_top2[:, qi],
            precomputed=pre_list[qi],
            return_tensor_score=True,
        )
        l_grd = l_grd + lq
        if m_tup is not None:
            match_by_q[qi] = m_tup
        if tag == "pos" and isinstance(mp_t, torch.Tensor):
            pos_scores.append(mp_t)
        elif tag == "neg" and isinstance(mp_t, torch.Tensor):
            neg_scores.append(mp_t)
    return l_grd / float(max(1, n_tot)), match_by_q, pos_scores, neg_scores


def weighted_valid_mask_loss(
    logits: torch.Tensor,
    target_logits: torch.Tensor,
    target_bin: torch.Tensor,
    weights: torch.Tensor,
    nh: int,
    nw: int,
) -> torch.Tensor:
    """Per-instance `w_m`-weighted `BCE + 0.5*soft_BCE + Dice + 0.4*boundary_BCE` inside `[:nh, :nw]`."""
    k_n = int(logits.shape[0])
    lg = logits[:, :, :nh, :nw].float().reshape(k_n, nh * nw)
    tb = target_bin[:, :, :nh, :nw].float().reshape(k_n, nh * nw)
    ts = torch.sigmoid(target_logits[:, :, :nh, :nw].float()).reshape(k_n, nh * nw)
    w = (weights.float() / weights.float().sum().clamp(min=1e-6)).reshape(k_n)

    bce_k = (
        F.binary_cross_entropy_with_logits(lg, tb, reduction="none").mean(dim=1)
        + 0.5 * F.binary_cross_entropy_with_logits(lg, ts, reduction="none").mean(dim=1)
    )
    pr = lg.sigmoid()
    inter = (pr * tb).sum(dim=1)
    denom = pr.sum(dim=1) + tb.sum(dim=1)
    dice_k = 1.0 - (2.0 * inter + 1e-5) / (denom + 1e-5)

    lg_4d = lg.reshape(k_n, 1, nh, nw)
    tb_4d = tb.reshape(k_n, 1, nh, nw)
    dil = F.max_pool2d(tb_4d, kernel_size=3, stride=1, padding=1)
    ero = -F.max_pool2d(-tb_4d, kernel_size=3, stride=1, padding=1)
    bnd = ((dil - ero) > 0.5).float()
    bnd_cnt = bnd.flatten(1).sum(dim=1)
    px_bce = F.binary_cross_entropy_with_logits(lg_4d, tb_4d, reduction="none")
    bnd_bce_k = torch.where(
        bnd_cnt > 0.5,
        (px_bce * bnd).flatten(1).sum(dim=1) / bnd_cnt.clamp(min=1.0),
        torch.zeros_like(bnd_cnt),
    )
    return ((bce_k + dice_k + 0.4 * bnd_bce_k) * w).sum()


def iou_gated_inst_seg_loss(
    pm_s_q: torch.Tensor,
    tm_t_q: torch.Tensor,
    match_tuple: tuple[torch.Tensor, ...],
    vh_m: int,
    vw_m: int,
    iou_thr: float = 0.25,
    max_k: int = 8,
) -> torch.Tensor:
    """`w_m`-weighted instance mask KD gated on matched `pair_iou >= 0.25` (with finite fallback if all `< 0.25`)."""
    if len(match_tuple) >= 4:
        s_i, t_orig_i, w_m, pair_iou = match_tuple[:4]
    else:
        s_i, t_orig_i, w_m = match_tuple[:3]
        pair_iou = torch.ones_like(w_m)

    keep = pair_iou >= float(iou_thr)
    if bool(keep.any().item()):
        s_cand = s_i[keep]
        t_cand = t_orig_i[keep]
        w_cand = w_m[keep]
        scale = 1.0
    else:
        # Graceful fallback when all matched boxes have IoU < 0.25: supervise single best-IoU pair softly so grads stay finite
        best_k = (w_m * pair_iou.clamp(min=0.05)).argmax().unsqueeze(0)
        s_cand = s_i[best_k]
        t_cand = t_orig_i[best_k]
        w_cand = torch.ones(1, device=pm_s_q.device, dtype=torch.float32)
        scale = float(pair_iou[best_k].clamp(min=0.05, max=float(iou_thr)).item())

    k_cap = min(int(max_k), int(s_cand.numel()))
    if int(s_cand.numel()) > k_cap:
        top_ord = torch.argsort(w_cand, descending=True)[:k_cap]
        s_sel, t_sel, w_sel = s_cand[top_ord], t_cand[top_ord], w_cand[top_ord]
    else:
        s_sel, t_sel, w_sel = s_cand, t_cand, w_cand

    tm_sub = tm_t_q[t_sel].unsqueeze(1)
    sm_sub = pm_s_q[s_sel].unsqueeze(1)
    return scale * weighted_valid_mask_loss(sm_sub, tm_sub, (tm_sub > 0.0).float(), w_sel, vh_m, vw_m)


def run_phase_pyramid(
    args: argparse.Namespace,
    model: SAM3StudentModel,
    sam3: torch.nn.Module,
    proc,
    data_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """Phase 1: Batched valid-region Dual-Pyramid KD (`[fpn0, fpn1, fpn2]` + `[hr0, hr1, emb2]`)."""
    no_mem = sam3.inst_interactive_predictor.model.no_mem_embed.detach().view(1, 256, 1, 1)

    for p in model.parameters():
        p.requires_grad_(False)
    for mod in (model.text_encoder, model.grounding_head, model.prompt_encoder, model.mask_decoder):
        mod.eval()

    if args.only_concept_highres:
        model.trunk.eval()
        model.neck.eval()
        hr_mods = _get_seg_cal_neck_modules(model, args)
        for m in hr_mods:
            m.train()
            for p in m.parameters():
                p.requires_grad_(True)
    else:
        model.trunk.train()
        model.trunk.set_freeze_bn(bool(args.freeze_bn))
        model.neck.train()
        for p in (*model.trunk.parameters(), *model.neck.parameters()):
            p.requires_grad_(True)

    use_student_amp = _use_student_amp(args, device)
    scaler = _make_grad_scaler(device, amp_dtype, use_student_amp)
    trunk_bn_trained = (not args.only_concept_highres) and (not args.freeze_bn)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=min(200, max(20, args.steps // 10)), total_steps=args.steps))

    bs = args.batch_size
    teacher_res = int(getattr(proc, "resolution", 1008))
    zip_path = data_dir / "datasets" / "train2017.zip"
    tcache_dir = getattr(args, "teacher_cache_dir", "")
    imgs = select_unlabeled_images_with_cache(
        list_unlabeled_zip_images(zip_path),
        TeacherTrunkCache(tcache_dir),
        seed=42,
    )
    ds = PyramidZipDataset(
        zip_path=zip_path,
        imgs=imgs,
        steps=args.steps,
        batch_size=bs,
        img_size=model.img_size,
        teacher_resolution=teacher_res,
        rank=rank,
        world_size=world_size,
        teacher_cache_dir=tcache_dir,
    )
    loader = _make_dataloader(ds, batch_size=bs, num_workers=args.num_workers, device=device, collate_fn=_collate_pyramid)
    bn_cal_loader = (
        DataLoader(_BNCalibZipDataset(zip_path, imgs[:512], img_size=model.img_size), batch_size=max(4, min(8, bs * 2)), shuffle=False, num_workers=0)
        if trunk_bn_trained
        else None
    )
    non_block = str(device).startswith("cuda")

    if rank == 0:
        print(
            f"[Phase: pyramid] backbone={model.backbone_name} only_cfpn_hr={args.only_concept_highres} "
            f"student_amp={use_student_amp} cache={bool(ds.teacher_cache.enabled)} "
            f"bs={bs}x{world_size} workers={args.num_workers} steps={args.steps}...",
            flush=True,
        )
    run_loss_t = torch.tensor(0.0, device=device)
    n_acc = 0
    t_last = time.perf_counter()
    n_stepped = 0

    for step, batch in enumerate(loader, start=1):
        x_t = batch["x_s"].to(device, non_blocking=non_block)
        hw56, hw112, hw224 = batch["hw56"], batch["hw112"], batch["hw224"]

        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            bb_out = forward_or_cached_teacher_batch(sam3, batch, device, non_block=non_block)
            t_cfpn = [f.float() for f in bb_out["backbone_fpn"]]
            t_sam2 = [f.float() for f in bb_out["sam2_backbone_out"]["backbone_fpn"]]
            t_emb2 = t_sam2[2] + no_mem.float()

        x_in = x_t if use_student_amp else x_t.float()
        with _student_ctx(device, amp_dtype, use_student_amp):
            if args.only_concept_highres:
                with torch.no_grad():
                    bb = model.trunk(x_in)
                    p2_mid, fpn2 = model.neck.encode_p2(bb)
                cfpn = model.neck.encode_concept(bb, p2_mid, fpn2)
                emb2, hr0, hr1 = None, None, None
            else:
                cfpn, emb2, (hr0, hr1) = model.encode_vision(x_in)

        with _fp32_ctx(device):
            if args.only_concept_highres:
                loss = (
                    valid_feature_kd_loss(cfpn[1], t_cfpn[1], hw112, pad_weight=0.10)
                    + valid_feature_kd_loss(cfpn[0], t_cfpn[0], hw224, pad_weight=0.10)
                )
            else:
                assert emb2 is not None and hr0 is not None and hr1 is not None
                loss = (
                    1.5 * valid_feature_kd_loss(cfpn[2], t_cfpn[2], hw56, pad_weight=0.25)
                    + 0.75 * valid_feature_kd_loss(cfpn[1], t_cfpn[1], hw112, pad_weight=0.10)
                    + 0.75 * valid_feature_kd_loss(cfpn[0], t_cfpn[0], hw224, pad_weight=0.10)
                    + 0.75 * valid_feature_kd_loss(emb2, t_emb2, hw56, pad_weight=0.25)
                    + 0.4 * valid_feature_kd_loss(hr1, t_sam2[1], hw112, pad_weight=0.10)
                    + 0.4 * valid_feature_kd_loss(hr0, t_sam2[0], hw224, pad_weight=0.10)
                )

        stepped, _ = _backward_and_step(loss, opt, scaler, trainable, device, world_size)
        if stepped:
            n_stepped += 1
        sched.step()
        run_loss_t = run_loss_t + loss.detach()
        n_acc += 1

        if rank == 0 and (step == 1 or step % 100 == 0 or step == args.steps):
            dt = (time.perf_counter() - t_last) / float(max(1, n_acc))
            print(
                f"[pyramid] Step {step}/{args.steps} | lr={sched.get_last_lr()[0]:.2e} | "
                f"loss={float(run_loss_t.item()) / n_acc:.4f} | stepped={n_stepped}/{step} | {dt:.2f}s/step",
                flush=True,
            )
            run_loss_t.zero_()
            n_acc = 0
            t_last = time.perf_counter()

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            if trunk_bn_trained and bn_cal_loader is not None:
                recalibrate_bn_stats(model, bn_cal_loader, device, max_batches=32)
            if rank == 0:
                save_student_ckpt(model, _step_ckpt_path(args.out_ckpt, step), {"phase": "pyramid", "steps": step})

    if trunk_bn_trained and bn_cal_loader is not None:
        n_bn = recalibrate_bn_stats(model, bn_cal_loader, device, max_batches=32)
        if rank == 0 and n_bn > 0:
            print(f"[pyramid] Recalibrated BatchNorm running stats over {n_bn} exact cumulative batches", flush=True)
    if rank == 0:
        save_student_ckpt(model, args.out_ckpt, {"phase": "pyramid", "steps": args.steps})


def _configure_grounding_trainable(
    args: argparse.Namespace,
    model: SAM3StudentModel,
) -> tuple[torch.optim.AdamW, list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.Tensor]]:
    """Configure Phase 2 (`grounding`) trainable parameter groups, optional DETR readout tuning, and `theta_init`."""
    for p in model.parameters():
        p.requires_grad_(False)
    for mod in (model.text_encoder, model.grounding_head, model.prompt_encoder, model.mask_decoder):
        mod.eval()

    # Adapt ALL `2.30M` parameters of `UniversalSegmentationHead` (`PixelDecoder` + `MaskPredictor` + `cross_attend_prompt` + heads)
    seg_head = model.grounding_head.segmentation_head
    seg_head.act_ckpt = False
    seg_head.train()
    for m in seg_head.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    seg_pix_params, seg_mp_params = [], []
    for name, p in seg_head.named_parameters():
        p.requires_grad_(True)
        if name.startswith("mask_predictor."):
            seg_mp_params.append(p)
        else:
            seg_pix_params.append(p)
    seg_params = seg_pix_params + seg_mp_params

    tune_readout = bool(getattr(args, "tune_readout", False))
    readout_params: list[torch.nn.Parameter] = []
    readout_init: list[torch.Tensor] = []

    if args.only_seg_head:
        model.trunk.eval()
        model.neck.eval()
        cfpn_hr_mods = _get_seg_cal_neck_modules(model, args)
        trunk_neck_params = []
        for m in cfpn_hr_mods:
            m.train()
            for p in m.parameters():
                p.requires_grad_(True)
                trunk_neck_params.append(p)
        if tune_readout:
            enable_frozen_detr_act_ckpt(model.grounding_head)
            readout_params, readout_init = setup_readout_tuning(model)
        groups = [
            {"params": trunk_neck_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": seg_pix_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": seg_mp_params, "lr": args.lr * 0.25, "weight_decay": 0.01},
        ]
    else:
        enable_frozen_detr_act_ckpt(model.grounding_head)
        if tune_readout:
            readout_params, readout_init = setup_readout_tuning(model)
        model.trunk.train()
        model.trunk.set_freeze_bn(bool(args.freeze_bn))
        model.neck.train()
        trunk_params = []
        for p in model.trunk.parameters():
            p.requires_grad_(True)
            trunk_params.append(p)
        neck_params = []
        for p in model.neck.parameters():
            p.requires_grad_(True)
            neck_params.append(p)
        trunk_neck_params = trunk_params + neck_params
        groups = [
            {"params": trunk_params, "lr": args.lr * 0.4, "weight_decay": 0.01},
            {"params": neck_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": seg_pix_params, "lr": args.lr * 0.5, "weight_decay": 0.01},
            {"params": seg_mp_params, "lr": args.lr * 0.2, "weight_decay": 0.01},
        ]

    if readout_params:
        groups.append({"params": readout_params, "lr": args.lr * 0.15, "weight_decay": 0.0})

    opt = torch.optim.AdamW(groups)
    all_trainable = trunk_neck_params + seg_params + readout_params
    return opt, all_trainable, readout_params, readout_init


def score_and_select_teacher_grounding(
    sam3: Any,
    bb_out: dict[str, Any],
    cand_ps: list[list[str]],
    encode_phrases_fn,
    m_per_img: int,
    device: str,
    pos_memory: dict[str, list[str]] | None = None,
    img_keys: list[str] | None = None,
    max_chunk_prompts: int = 32,
) -> dict[str, Any]:
    """Score candidate zero-label phrases per image with `sam3` and slice down to `m_per_img` selected prompts."""
    from sam3.model.box_ops import box_cxcywh_to_xyxy
    from sam3.model.data_misc import FindStage

    b_sz = len(cand_ps)
    img_chunks: list[list[int]] = []
    cur_chunk: list[int] = []
    cur_n = 0
    cap = max(1, int(max_chunk_prompts))
    for bi in range(b_sz):
        ki = max(1, len(cand_ps[bi]))
        if cur_chunk and (cur_n + ki > cap):
            img_chunks.append(cur_chunk)
            cur_chunk = []
            cur_n = 0
        cur_chunk.append(bi)
        cur_n += ki
    if cur_chunk:
        img_chunks.append(cur_chunk)

    sel_phrases_all: list[str] = []
    sel_img_ids_all: list[int] = []
    slf_parts, slm_parts = [], []
    z_pres_parts, z_cond_parts, bx_parts, pb_parts = [], [], [], []
    hs_parts, enc_hs_parts, pae_parts, pm_parts = [], [], [], []

    for chunk_b in img_chunks:
        c_phrases: list[str] = []
        c_img_ids: list[int] = []
        c_spans: list[tuple[int, int, int]] = []
        for bi in chunk_b:
            s_off = len(c_phrases)
            cp_i = cand_ps[bi]
            c_phrases.extend(cp_i)
            c_img_ids.extend([bi] * len(cp_i))
            c_spans.append((bi, s_off, len(c_phrases)))

        n_c = len(c_phrases)
        c_img_ids_t = torch.tensor(c_img_ids, dtype=torch.long, device=device)
        tlf_c, tlm_c, slf_c, slm_c = encode_phrases_fn(c_phrases)

        find_c = FindStage(
            img_ids=c_img_ids_t,
            text_ids=torch.arange(n_c, dtype=torch.long, device=device),
            input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
            input_points=None, input_points_mask=None,
        )
        bb_c = {**bb_out, "language_features": tlf_c, "language_mask": tlm_c}
        pt_c, pm_c, bb_c = sam3._encode_prompt(bb_c, find_c, sam3._get_dummy_prompt(num_prompts=n_c))
        bb_c, enc_c, _ = sam3._run_encoder(bb_c, find_c, pt_c, pm_c)
        out_c = {"encoder_hidden_states": enc_c["encoder_hidden_states"]}
        out_c, hs_c_all = sam3._run_decoder(
            memory=enc_c["encoder_hidden_states"], pos_embed=enc_c["pos_embed"], src_mask=enc_c["padding_mask"],
            out=out_c, prompt=pt_c, prompt_mask=pm_c, encoder_out=enc_c,
        )

        z_pres_c = out_c["presence_logit_dec"].float()[:, 0]
        z_cond_c = out_c["pred_logits"].float().squeeze(-1)
        pb_c = out_c["pred_boxes"].float()
        bx_c = (out_c["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out_c else box_cxcywh_to_xyxy(pb_c)).clamp(0.0, 1.0)

        pres_p = z_pres_c.sigmoid()
        joint_max = (pres_p.unsqueeze(1) * z_cond_c.sigmoid()).max(dim=1).values
        scores_np = torch.stack([pres_p, joint_max], dim=1).detach().cpu().numpy()

        sel_c_idx: list[int] = []
        for bi, s_off, e_off in c_spans:
            sel_rel, sel_p, strong_pos = select_prompts_from_teacher_scores(
                cand_ps[bi],
                scores_np[s_off:e_off, 0],
                scores_np[s_off:e_off, 1],
                m_select=m_per_img,
            )
            if pos_memory is not None and img_keys is not None and strong_pos:
                if len(pos_memory) >= 65536 and img_keys[bi] not in pos_memory:
                    pos_memory.pop(next(iter(pos_memory)), None)
                prev_pos = pos_memory.get(img_keys[bi], [])
                pos_memory[img_keys[bi]] = list(dict.fromkeys([*strong_pos, *prev_pos]))[:12]

            for r in sel_rel:
                sel_c_idx.append(s_off + r)
            sel_phrases_all.extend(sel_p)
            sel_img_ids_all.extend([bi] * len(sel_p))

        idx_t = torch.tensor(sel_c_idx, dtype=torch.long, device=device)
        slf_parts.append(slf_c[:, idx_t])
        slm_parts.append(slm_c[idx_t])
        z_pres_parts.append(z_pres_c[idx_t])
        z_cond_parts.append(z_cond_c[idx_t])
        bx_parts.append(bx_c[idx_t])
        pb_parts.append(pb_c[idx_t])
        hs_parts.append(hs_c_all[:, idx_t])
        enc_hs_parts.append(enc_c["encoder_hidden_states"][:, idx_t])
        pae_parts.append(enc_c["prompt_after_enc"][:, idx_t])
        pm_parts.append(pm_c[idx_t])

    def _cat(parts: list[torch.Tensor], dim: int) -> torch.Tensor:
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=dim)

    hs_t_all = _cat(hs_parts, dim=1)
    enc_hs_t = _cat(enc_hs_parts, dim=1)
    t_h, t_w = bb_out["backbone_fpn"][-1].shape[-2:]
    n_sel = len(sel_phrases_all)
    t_fused = enc_hs_t[: t_h * t_w].permute(1, 2, 0).reshape(n_sel, -1, t_h, t_w)

    return {
        "flat_phrases": sel_phrases_all,
        "flat_img_ids": sel_img_ids_all,
        "img_ids_t": torch.tensor(sel_img_ids_all, dtype=torch.long, device=device),
        "slf_b": _cat(slf_parts, dim=1),
        "slm_b": _cat(slm_parts, dim=0),
        "z_pres_t": _cat(z_pres_parts, dim=0),
        "z_cond_t": _cat(z_cond_parts, dim=0),
        "bx_t": _cat(bx_parts, dim=0),
        "pred_boxes_t": _cat(pb_parts, dim=0),
        "hs_t_all": hs_t_all,
        "hs_t_top2": hs_t_all[-2:].float(),
        "enc_hs_t": enc_hs_t,
        "prompt_after_enc_t": _cat(pae_parts, dim=1),
        "pm_t": _cat(pm_parts, dim=0),
        "t_fused": t_fused,
    }


def run_phase_grounding(
    args: argparse.Namespace,
    model: SAM3StudentModel,
    sam3: torch.nn.Module,
    proc,
    data_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """Phase 2: Zero-Label Open-Vocab Teacher-Scored Grounding + `F_fused` + `UniversalSegmentationHead` KD."""
    from sam3.model.box_ops import box_cxcywh_to_xyxy
    from sam3.model.data_misc import FindStage

    no_mem = sam3.inst_interactive_predictor.model.no_mem_embed.detach().view(1, 256, 1, 1)
    tokenizer = build_sam3_tokenizer(args.repos_dir)

    use_student_amp = _use_student_amp(args, device)
    scaler = _make_grad_scaler(device, amp_dtype, use_student_amp)
    trunk_bn_trained = (not args.only_seg_head) and (not args.freeze_bn)

    opt, all_trainable, readout_params, readout_init = _configure_grounding_trainable(args, model)
    anchor_w = float(getattr(args, "readout_anchor_w", 100.0))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=150, total_steps=args.total_schedule_steps))

    rng = random.Random(2029)
    if args.resume_state and Path(args.resume_state).exists():
        st = torch.load(args.resume_state, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model_raw"], strict=True)
        model.trunk.set_freeze_bn(bool(args.freeze_bn))
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        if "scaler" in st and scaler.is_enabled():
            scaler.load_state_dict(st["scaler"])
        if "rng_state" in st:
            rng.setstate(st["rng_state"])
        if rank == 0:
            print(f"Resumed grounding phase from {args.resume_state} at step {args.start_step}", flush=True)

    zip_path = data_dir / "datasets" / "train2017.zip"
    tcache_dir = getattr(args, "teacher_cache_dir", "")
    imgs = select_unlabeled_images_with_cache(
        list_unlabeled_zip_images(zip_path),
        TeacherTrunkCache(tcache_dir),
        seed=303,
    )
    calib_imgs = imgs[:512]
    vocab = load_zero_label_vocab(getattr(args, "vocab_file", ""))

    # Pre-sample lightweight `(rel_p, cand_p)` schedule on main thread from standalone zero-label vocabulary
    # so DataLoader workers stay lean and multi-GPU ranks get guaranteed disjoint batches!
    bs = args.batch_size
    m_per_img = args.prompts_per_image
    k_pool = max(m_per_img, int(getattr(args, "vocab_pool_size", 8)))
    rank_items: list[tuple[str, list[str]]] = []
    for step in range(args.start_step + 1, args.end_step + 1):
        step_items: list[tuple[str, list[str]]] = []
        for gbi in range(bs * world_size):
            rel_p = imgs[((step - 1) * bs * world_size + gbi) % len(imgs)]
            cand_p = sample_zero_label_candidates(vocab, rng, k_pool=k_pool)
            step_items.append((rel_p, cand_p))
        rank_items.extend(step_items[rank * bs : (rank + 1) * bs])

    teacher_res = int(getattr(proc, "resolution", 1008))
    ds = GroundingZipDataset(
        zip_path=zip_path,
        items=rank_items,
        img_size=model.img_size,
        teacher_resolution=teacher_res,
        teacher_cache_dir=tcache_dir,
    )
    loader = _make_dataloader(ds, batch_size=bs, num_workers=args.num_workers, device=device, collate_fn=_collate_grounding)
    bn_cal_loader = (
        DataLoader(_BNCalibZipDataset(zip_path, calib_imgs, img_size=model.img_size), batch_size=8, shuffle=False, num_workers=0)
        if trunk_bn_trained
        else None
    )
    non_block = str(device).startswith("cuda")

    t_txt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    s_txt_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    pos_memory: dict[str, list[str]] = load_pos_concepts_cache(tcache_dir)
    online_rng = random.Random(4049 + rank * 10007)
    with torch.no_grad(), _amp_ctx(device, amp_dtype):
        tv_d = sam3.backbone.forward_text(["visual"], device=device)
        t_vis_lf, t_vis_lm = tv_d["language_features"], tv_d["language_mask"]
        sv_f, sv_m = model.text_encoder.forward_tokens(tokenizer(["visual"], context_length=32).to(device))

    def _encode_batch_phrases(phrases: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(t_txt_cache) > 4096:
            t_txt_cache.clear()
            s_txt_cache.clear()
        missing = [p for p in dict.fromkeys(phrases) if p not in t_txt_cache]
        if missing:
            with torch.no_grad(), _amp_ctx(device, amp_dtype):
                td = sam3.backbone.forward_text(missing, device=device)
                tlf, tlm = td["language_features"], td["language_mask"]
                tok = tokenizer(missing, context_length=32).to(device)
                slf, slm = model.text_encoder.forward_tokens(tok)
                for i, p in enumerate(missing):
                    t_txt_cache[p] = (tlf[:, i : i + 1], tlm[i : i + 1])
                    s_txt_cache[p] = (slf[:, i : i + 1], slm[i : i + 1])
        return (
            torch.cat([t_txt_cache[p][0] for p in phrases], dim=1),
            torch.cat([t_txt_cache[p][1] for p in phrases], dim=0),
            torch.cat([s_txt_cache[p][0] for p in phrases], dim=1),
            torch.cat([s_txt_cache[p][1] for p in phrases], dim=0),
        )

    if rank == 0:
        print(
            f"[Phase: grounding] zero-label vocab={len(vocab['all'])} pool={k_pool}->{m_per_img} pos_mem={len(pos_memory)} "
            f"backbone={model.backbone_name} neck={getattr(model, 'neck_variant', 'dual')} "
            f"tune_readout={bool(readout_params)} student_amp={use_student_amp} cache={bool(ds.teacher_cache.enabled)} "
            f"bs={bs}x{world_size}x{m_per_img} prompts workers={args.num_workers} | steps {args.start_step + 1}..{args.end_step}...",
            flush=True,
        )
    run_loss_t = torch.tensor(0.0, device=device)
    n_acc = 0
    t_last = time.perf_counter()
    pos_ps_t: list[torch.Tensor] = []
    neg_ps_t: list[torch.Tensor] = []

    for step, batch in enumerate(loader, start=args.start_step + 1):
        x_t = batch["x_s"].to(device, non_blocking=non_block)
        hw56, hw112, hw224 = batch["hw56"], batch["hw112"], batch["hw224"]
        step_off = (step - args.start_step - 1) * bs
        step_img_keys = [teacher_cache_key(rank_items[step_off + bi][0]) for bi in range(len(hw56))]
        cand_ps = resolve_step_candidates(
            batch["cand_ps"], step_img_keys, pos_memory, vocab, online_rng,
            m_per_img=m_per_img, vocab_pool_size=k_pool,
        )

        # Vectorized teacher forward + zero-label candidate scoring & selection!
        with torch.no_grad(), _amp_ctx(device, amp_dtype):
            bb_out = forward_or_cached_teacher_batch(sam3, batch, device, non_block=non_block)
            t_cfpn = bb_out["backbone_fpn"]
            t_sam2 = bb_out["sam2_backbone_out"]["backbone_fpn"]
            t_emb2 = t_sam2[2] + no_mem.to(t_sam2[2].dtype)

            sel_t = score_and_select_teacher_grounding(
                sam3=sam3,
                bb_out=bb_out,
                cand_ps=cand_ps,
                encode_phrases_fn=_encode_batch_phrases,
                m_per_img=m_per_img,
                device=device,
                pos_memory=pos_memory,
                img_keys=step_img_keys,
            )
            flat_phrases = sel_t["flat_phrases"]
            flat_img_ids = sel_t["flat_img_ids"]
            n_tot = len(flat_phrases)
            img_ids_t = sel_t["img_ids_t"]
            slf_b, slm_b = sel_t["slf_b"], sel_t["slm_b"]
            z_pres_t, z_cond_t, bx_t = sel_t["z_pres_t"], sel_t["z_cond_t"], sel_t["bx_t"]
            hs_t_all, hs_t_top2 = sel_t["hs_t_all"], sel_t["hs_t_top2"]
            t_fused = sel_t["t_fused"]

            joint_t_max = (z_pres_t.sigmoid().unsqueeze(1) * z_cond_t.sigmoid()).max(dim=1).values
            pos_q_idx = torch.nonzero(joint_t_max > 0.12, as_tuple=False).squeeze(-1)
            if pos_q_idx.numel() > 8:
                pos_q_idx = pos_q_idx[torch.topk(joint_t_max[pos_q_idx], k=8).indices]
            g_sz = model.grid_size
            m_sz = 4 * g_sz
            t_seg_masks, t_sem_masks, t_inst_emb = None, None, None
            if pos_q_idx.numel() > 0:
                seg_t = forward_seg_with_embeds(
                    sam3.segmentation_head,
                    backbone_feats=t_cfpn,
                    obj_queries=hs_t_all[:, pos_q_idx],
                    image_ids=img_ids_t[pos_q_idx],
                    encoder_hidden_states=sel_t["enc_hs_t"][:, pos_q_idx],
                    prompt=sel_t["prompt_after_enc_t"][:, pos_q_idx],
                    prompt_mask=sel_t["pm_t"][pos_q_idx],
                )
                t_seg_masks = F.interpolate(seg_t["pred_masks"].float(), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
                t_sem_masks = F.interpolate(seg_t["semantic_seg"].float(), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
                t_inst_emb = F.interpolate(seg_t["instance_embeds"].float(), size=(m_sz, m_sz), mode="bilinear", align_corners=False)

            # Optional 1-box visual exemplar on image 0 from highest-confidence positive query
            ex_seed = None
            ex_target = None
            if (not args.only_seg_head) and args.exemplar_every > 0 and (step % args.exemplar_every == 0):
                im0_mask = (img_ids_t == 0) & (joint_t_max > 0.40)
                if im0_mask.any():
                    q0 = int(torch.nonzero(im0_mask, as_tuple=False)[0].item())
                    jt0 = z_pres_t[q0].sigmoid() * z_cond_t[q0].sigmoid()
                    top_k0 = int(jt0.argmax().item())
                    cxcy = sel_t["pred_boxes_t"][q0, top_k0].float().clone()
                    cxcy[0] = (cxcy[0] + rng.uniform(-0.02, 0.02)).clamp(0.02, 0.98)
                    cxcy[1] = (cxcy[1] + rng.uniform(-0.02, 0.02)).clamp(0.02, 0.98)
                    cxcy[2] = (cxcy[2] * rng.uniform(0.95, 1.05)).clamp(0.02, 1.0)
                    cxcy[3] = (cxcy[3] * rng.uniform(0.95, 1.05)).clamp(0.02, 1.0)
                    ex_seed = cxcy.view(1, 1, 4)
                    find_e = FindStage(
                        img_ids=torch.zeros(1, dtype=torch.long, device=device),
                        text_ids=torch.zeros(1, dtype=torch.long, device=device),
                        input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                        input_points=None, input_points_mask=None,
                    )
                    bb_e = {**bb_out, "language_features": t_vis_lf, "language_mask": t_vis_lm}
                    geo_e = sam3._get_dummy_prompt(num_prompts=1)
                    geo_e.append_boxes(ex_seed, torch.ones((1, 1), dtype=torch.long, device=device))
                    pe_t, pme_t, bb_e = sam3._encode_prompt(bb_e, find_e, geo_e)
                    bb_e, ence_t, _ = sam3._run_encoder(bb_e, find_e, pe_t, pme_t)
                    oe_t, hse_t = sam3._run_decoder(
                        memory=ence_t["encoder_hidden_states"], pos_embed=ence_t["pos_embed"], src_mask=ence_t["padding_mask"],
                        out={"encoder_hidden_states": ence_t["encoder_hidden_states"]}, prompt=pe_t, prompt_mask=pme_t, encoder_out=ence_t,
                    )
                    ex_target = (
                        oe_t["presence_logit_dec"].float()[0, 0],
                        oe_t["pred_logits"].float()[0, :, 0],
                        (oe_t["pred_boxes_xyxy"][0].float() if "pred_boxes_xyxy" in oe_t else box_cxcywh_to_xyxy(oe_t["pred_boxes"][0].float())).clamp(0.0, 1.0),
                        hse_t[-2:, 0].float(),
                    )

        if tcache_dir and step % 100 == 0:
            _sync_and_save_pos_concepts(tcache_dir, pos_memory, rank=rank, world_size=world_size)

        skip_local_backward = False
        if args.only_seg_head and not readout_params:
            local_has_pos = 1 if pos_q_idx.numel() > 0 else 0
            if world_size > 1 and dist.is_available() and dist.is_initialized():
                any_pos = torch.tensor([local_has_pos], dtype=torch.int32, device=device)
                dist.all_reduce(any_pos, op=dist.ReduceOp.SUM)
                if int(any_pos.item()) == 0:
                    sched.step()
                    continue
                skip_local_backward = local_has_pos == 0
            elif local_has_pos == 0:
                sched.step()
                continue

        # Student forward under AMP (when enabled) + loss math strictly in FP32
        loss = torch.tensor(0.0, device=device)
        if not skip_local_backward:
            x_in = x_t if use_student_amp else x_t.float()
            slf_in = slf_b if use_student_amp else slf_b.float()
            sv_in = sv_f if use_student_amp else sv_f.float()
            grd_ctx = (contextlib.nullcontext() if readout_params else torch.no_grad()) if args.only_seg_head else contextlib.nullcontext()

            if args.only_seg_head:
                with torch.no_grad(), _student_ctx(device, amp_dtype, use_student_amp):
                    bb_s = model.trunk(x_in)
                    p2_mid_s, fpn2_s = model.neck.encode_p2(bb_s)
                with grd_ctx, _student_ctx(device, amp_dtype, use_student_amp):
                    out_s, _ = model.forward_grounding([fpn2_s], slf_in, slm_b, valid_hw56=hw56, img_ids=img_ids_t)
                with _student_ctx(device, amp_dtype, use_student_amp):
                    cfpn_s = model.neck.encode_concept(bb_s, p2_mid_s, fpn2_s)
                emb2_s, hr0_s, hr1_s, oe_s = None, None, None, None
            else:
                with _student_ctx(device, amp_dtype, use_student_amp):
                    cfpn_s, emb2_s, (hr0_s, hr1_s) = model.encode_vision(x_in)
                    out_s, _ = model.forward_grounding(cfpn_s, slf_in, slm_b, valid_hw56=hw56, img_ids=img_ids_t)
                    oe_s = None
                    if ex_seed is not None and ex_target is not None:
                        oe_s, _ = model.forward_grounding(
                            [f[:1] for f in cfpn_s], sv_in, sv_m,
                            valid_hw56=hw56[:1],
                            boxes_cxcywh=ex_seed.float(),
                            box_labels=torch.ones((1, 1), dtype=torch.long, device=device),
                        )

            with grd_ctx, _fp32_ctx(device):
                z_pres_s = out_s["presence_logit_dec"].float()[:, 0]
                z_cond_s = out_s["pred_logits"].float().squeeze(-1)
                bx_s = (out_s["pred_boxes_xyxy"].float() if "pred_boxes_xyxy" in out_s else box_cxcywh_to_xyxy(out_s["pred_boxes"].float())).clamp(0.0, 1.0)
                hs_s_top2 = out_s["_hs_all"][-2:].float()
                l_grd_raw, match_by_q, p_sc, n_sc = batch_smooth_grounding_loss(
                    z_pres_s, z_cond_s, bx_s, hs_s_top2,
                    z_pres_t, z_cond_t, bx_t, hs_t_top2,
                )
                pos_ps_t.extend(p_sc)
                neg_ps_t.extend(n_sc)
            l_grd = l_grd_raw if (not args.only_seg_head or readout_params) else torch.tensor(0.0, device=device)

            with _fp32_ctx(device):
                if args.only_seg_head:
                    l_feat = 0.5 * (
                        valid_feature_kd_loss(cfpn_s[1], t_cfpn[1], hw112, raw_weight=1.0, pad_weight=0.10)
                        + valid_feature_kd_loss(cfpn_s[0], t_cfpn[0], hw224, raw_weight=1.0, pad_weight=0.10)
                    )
                    l_fus = torch.tensor(0.0, device=device)
                    l_ex = torch.tensor(0.0, device=device)
                else:
                    assert emb2_s is not None and hr0_s is not None and hr1_s is not None
                    l_feat = (
                        valid_feature_kd_loss(cfpn_s[2], t_cfpn[2], hw56, pad_weight=0.25)
                        + 0.4 * valid_feature_kd_loss(cfpn_s[1], t_cfpn[1], hw112, raw_weight=1.0, pad_weight=0.10)
                        + 0.4 * valid_feature_kd_loss(cfpn_s[0], t_cfpn[0], hw224, raw_weight=1.0, pad_weight=0.10)
                        + 0.3 * valid_feature_kd_loss(emb2_s, t_emb2, hw56, pad_weight=0.25)
                        + 0.15 * valid_feature_kd_loss(hr1_s, t_sam2[1], hw112, pad_weight=0.10)
                        + 0.15 * valid_feature_kd_loss(hr0_s, t_sam2[0], hw224, pad_weight=0.10)
                    )
                    s_fused = out_s["encoder_hidden_states"][: g_sz * g_sz].permute(1, 2, 0).reshape(n_tot, 256, g_sz, g_sz)
                    l_fus = valid_feature_kd_loss(s_fused, t_fused, [hw56[i] for i in flat_img_ids], pad_weight=0.25)
                    l_ex = torch.tensor(0.0, device=device)
                    if oe_s is not None and ex_target is not None:
                        eb_s = (oe_s["pred_boxes_xyxy"][0].float() if "pred_boxes_xyxy" in oe_s else box_cxcywh_to_xyxy(oe_s["pred_boxes"][0].float())).clamp(0.0, 1.0)
                        l_ex, _, _, _ = smooth_grounding_loss(
                            oe_s["presence_logit_dec"].float()[0, 0], oe_s["pred_logits"].float()[0, :, 0], eb_s, oe_s["_hs_all"][-2:, 0].float(),
                            *ex_target,
                            return_tensor_score=True,
                        )

            l_seg = torch.tensor(0.0, device=device)
            l_pix = torch.tensor(0.0, device=device)
            if pos_q_idx.numel() > 0 and t_seg_masks is not None and t_sem_masks is not None and t_inst_emb is not None:
                enc_s = out_s["_enc_out"]
                # Detach 56x56 DETR memory & queries from 224x224 pixel loss so fpn2 stays purely aligned to semantic grounding!
                with _student_ctx(device, amp_dtype, use_student_amp):
                    seg_s = forward_seg_with_embeds(
                        model.grounding_head.segmentation_head,
                        backbone_feats=[cfpn_s[0], cfpn_s[1], cfpn_s[2].detach()],
                        obj_queries=out_s["_hs_all"][:, pos_q_idx].detach(),
                        image_ids=enc_s["img_ids"][pos_q_idx],
                        encoder_hidden_states=enc_s["encoder_hidden_states"][:, pos_q_idx].detach(),
                        prompt=enc_s["prompt_after_enc"][:, pos_q_idx].detach(),
                        prompt_mask=enc_s["prompt_mask"][pos_q_idx],
                    )
                with _fp32_ctx(device):
                    pos_q_list = pos_q_idx.tolist()
                    l_pix = valid_raw_embed_loss(
                        seg_s["instance_embeds"].float(),
                        t_inst_emb,
                        [hw224[flat_img_ids[qi]] for qi in pos_q_list],
                    )
                    pm_s_all = seg_s["pred_masks"].float()
                    sm_s_all = seg_s["semantic_seg"].float()
                    n_seg = 0
                    for li, qi in enumerate(pos_q_list):
                        vh_m, vw_m = hw224[flat_img_ids[qi]]
                        sm_l = valid_mask_loss(sm_s_all[li : li + 1], t_sem_masks[li : li + 1], (t_sem_masks[li : li + 1] > 0.0).float(), vh_m, vw_m)
                        if qi in match_by_q:
                            inst_l = iou_gated_inst_seg_loss(pm_s_all[li], t_seg_masks[li], match_by_q[qi], vh_m, vw_m)
                            l_seg = l_seg + inst_l + 0.35 * sm_l
                        else:
                            l_seg = l_seg + 0.35 * sm_l
                        n_seg += 1
                    if n_seg > 0:
                        l_seg = l_seg / float(n_seg)

            with _fp32_ctx(device):
                l_anc = compute_readout_anchor_loss(readout_params, readout_init, anchor_w) if readout_params else torch.tensor(0.0, device=device)
                if args.only_seg_head:
                    loss = l_feat + l_grd + 1.5 * l_pix + 1.5 * l_seg + l_anc
                else:
                    loss = 0.55 * l_feat + l_grd + args.fusion_kd_weight * l_fus + 1.0 * l_pix + 1.25 * l_seg + 0.5 * l_ex + l_anc

        _backward_and_step(loss, opt, scaler, all_trainable, device, world_size, skip_backward=skip_local_backward)
        sched.step()
        run_loss_t = run_loss_t + loss.detach()
        n_acc += 1

        if rank == 0 and (step == args.start_step + 1 or step % 150 == 0 or step == args.end_step):
            dt = (time.perf_counter() - t_last) / float(max(1, n_acc))
            pp = float(torch.stack(pos_ps_t).mean().item()) if pos_ps_t else 0.0
            np_ = float(torch.stack(neg_ps_t).mean().item()) if neg_ps_t else 0.0
            print(
                f"[grounding] Step {step}/{args.end_step} | lr={sched.get_last_lr()[0]:.2e} | "
                f"loss={float(run_loss_t.item()) / n_acc:.4f} | pos_p={pp:.3f} neg_p={np_:.3f} | {dt:.2f}s/step",
                flush=True,
            )
            run_loss_t.zero_()
            n_acc = 0
            t_last = time.perf_counter()
            pos_ps_t.clear()
            neg_ps_t.clear()
        elif rank != 0 and (step % 150 == 0):
            # Prevent unbounded tensor list growth on non-zero ranks
            pos_ps_t.clear()
            neg_ps_t.clear()

        if args.save_every > 0 and step % args.save_every == 0 and step < args.end_step:
            if trunk_bn_trained and bn_cal_loader is not None:
                recalibrate_bn_stats(model, bn_cal_loader, device, max_batches=32)
            if rank == 0:
                save_student_ckpt(model, _step_ckpt_path(args.out_ckpt, step), {"phase": "grounding", "step": step})

    if tcache_dir:
        _sync_and_save_pos_concepts(tcache_dir, pos_memory, rank=rank, world_size=world_size)

    if trunk_bn_trained and bn_cal_loader is not None:
        n_bn = recalibrate_bn_stats(model, bn_cal_loader, device, max_batches=32)
        if rank == 0 and n_bn > 0:
            print(f"[grounding] Recalibrated BatchNorm running stats over {n_bn} exact cumulative batches", flush=True)

    if rank == 0:
        if args.save_state:
            sp = Path(args.save_state)
            sp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_raw": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(),
                    "rng_state": rng.getstate(),
                    "step": args.end_step,
                },
                sp,
            )
        save_student_ckpt(model, args.out_ckpt, {"phase": "grounding", "step": args.end_step})


def sample_teacher_interactive_proposals(
    sam3: Any,
    stt: dict[str, Any],
    nh: int,
    nw: int,
    nh224: int,
    nw224: int,
    m_sz: int,
    rng: random.Random,
    device: str,
    max_proposals: int = 2,
    grid_side: int = 3,
    iou_thr: float = 0.85,
    min_area_224: int = 17,
    dedup_iou_thr: float = 0.55,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Generate deduplicated `(tgt_bin, box_896)` proposals purely from SAM 3 teacher on a jittered point grid."""
    g = max(1, int(grid_side))
    pts_xy: list[list[float]] = []
    for gy in range(g):
        for gx in range(g):
            ux = (gx + rng.uniform(0.20, 0.80)) / float(g)
            uy = (gy + rng.uniform(0.20, 0.80)) / float(g)
            px = float(np.clip(ux * nw, 2.0, max(2.0, float(nw) - 2.0)))
            py = float(np.clip(uy * nh, 2.0, max(2.0, float(nh) - 2.0)))
            pts_xy.append([px, py])

    pts_b = np.asarray(pts_xy, dtype=np.float32)[:, None, :]
    lbl_b = np.ones((len(pts_xy), 1), dtype=np.int32)
    try:
        tm_np, ti_np, _ = sam3.predict_inst(
            stt,
            point_coords=pts_b,
            point_labels=lbl_b,
            multimask_output=True,
            return_logits=True,
        )
        if tm_np.ndim == 3:
            tm_np = tm_np[None, ...]
            ti_np = ti_np[None, ...]
    except (TypeError, ValueError, AssertionError, RuntimeError):
        tm_list, ti_list = [], []
        for p_idx in range(len(pts_xy)):
            m1, i1, _ = sam3.predict_inst(
                stt,
                point_coords=pts_b[p_idx],
                point_labels=lbl_b[p_idx],
                multimask_output=True,
                return_logits=True,
            )
            tm_list.append(m1)
            ti_list.append(i1)
        tm_np = np.stack(tm_list, axis=0)
        ti_np = np.stack(ti_list, axis=0)

    p_cnt, c_cnt, h_m, w_m = tm_np.shape
    tm_224 = F.interpolate(
        torch.as_tensor(tm_np, dtype=torch.float32, device=device).reshape(p_cnt * c_cnt, 1, h_m, w_m),
        size=(m_sz, m_sz),
        mode="bilinear",
        align_corners=False,
    ).reshape(p_cnt, c_cnt, m_sz, m_sz)

    tbin_all = (tm_224 > 0.0).float()
    if nh224 < m_sz:
        tbin_all[:, :, nh224:, :] = 0.0
    if nw224 < m_sz:
        tbin_all[:, :, :, nw224:] = 0.0

    areas = tbin_all[:, :, :nh224, :nw224].flatten(2).sum(dim=-1).detach().cpu().numpy()
    max_valid_area = 0.94 * float(nh224 * nw224)
    min_a = max(1, int(min_area_224))

    cands: list[tuple[float, int, int]] = []
    for pi in range(p_cnt):
        for ci in range(c_cnt):
            sc = float(ti_np[pi, ci])
            ar = float(areas[pi, ci])
            if sc > float(iou_thr) and ar >= float(min_a) and ar <= max_valid_area:
                cands.append((sc + rng.uniform(0.0, 0.015), pi, ci))
    cands.sort(key=lambda x: x[0], reverse=True)

    rollouts: list[tuple[torch.Tensor, torch.Tensor]] = []
    kept_valid: list[torch.Tensor] = []
    for _, pi, ci in cands:
        if len(rollouts) >= int(max_proposals):
            break
        m_bin = tbin_all[pi, ci]
        mv = m_bin[:nh224, :nw224]
        is_dup = False
        for prev_v in kept_valid:
            inter = float((mv * prev_v).sum().item())
            union = float(((mv + prev_v) > 0.0).float().sum().clamp(min=1.0).item())
            if (inter / union) >= float(dedup_iou_thr):
                is_dup = True
                break
        if is_dup:
            continue
        ys_t, xs_t = torch.where(mv > 0.5)
        if ys_t.numel() < min_a:
            continue
        b896 = torch.tensor(
            [
                float(xs_t.min()) * 4.0,
                float(ys_t.min()) * 4.0,
                min(float(nw), float(xs_t.max() + 1) * 4.0),
                min(float(nh), float(ys_t.max() + 1) * 4.0),
            ],
            device=device,
            dtype=torch.float32,
        )
        kept_valid.append(mv)
        rollouts.append((m_bin, b896))
    return rollouts


def run_phase_interactive(
    args: argparse.Namespace,
    model: SAM3StudentModel,
    sam3: torch.nn.Module,
    proc,
    data_dir: Path,
    device: str,
    amp_dtype: torch.dtype,
    rank: int = 0,
    world_size: int = 1,
) -> None:
    """Phase 3: Zero-Label Pure Interactive `MaskDecoder` KD (`0.00%` concept/box/mask drift, teacher-only supervision)."""
    no_mem = sam3.inst_interactive_predictor.model.no_mem_embed.detach().view(1, 256, 1, 1)

    for m in (model.trunk, model.neck, model.grounding_head, model.text_encoder):
        m.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    int_mods = _get_interactive_modules(model)
    trainable = []
    for m in int_mods:
        m.train()
        for p in m.parameters():
            p.requires_grad_(True)
            trainable.append(p)

    use_student_amp = _use_student_amp(args, device)
    scaler = _make_grad_scaler(device, amp_dtype, use_student_amp)
    teacher_cache = TeacherTrunkCache(getattr(args, "teacher_cache_dir", ""))
    non_block = str(device).startswith("cuda")

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, build_lr_lambda(warmup_steps=200, total_steps=args.steps))
    rng = random.Random(2030 + rank * 100003)

    coco_zip = data_dir / "datasets" / "train2017.zip"
    imgs = select_unlabeled_images_with_cache(
        list_unlabeled_zip_images(coco_zip),
        teacher_cache,
        seed=42,
    )
    if world_size > 1:
        imgs = imgs[rank::world_size]
    reader = LazyZipReader(str(coco_zip))

    hq_items = list_unlabeled_hqseg_train_images(
        data_dir / "datasets" / "DIS5K.zip",
        data_dir / "datasets" / "thin_object_detection.zip",
    )
    random.Random(99).shuffle(hq_items)
    if world_size > 1 and hq_items:
        hq_items = hq_items[rank::world_size]
    hq_ds = UnlabeledMultiZipDataset(hq_items) if hq_items else None

    prop_grid_side = int(getattr(args, "proposal_grid_side", 3))
    prop_iou_thr = float(getattr(args, "proposal_iou_thr", 0.85))

    if rank == 0:
        print(
            f"[Phase: interactive] Zero-Label MaskDecoder KD ({args.steps} steps, world_size={world_size}, "
            f"student_amp={use_student_amp}, cache={bool(teacher_cache.enabled)}, "
            f"grid={prop_grid_side}x{prop_grid_side} iou>{prop_iou_thr:.2f}, "
            f"unlabeled_hq={len(hq_ds) if hq_ds else 0}, dynamic_multimask_stability={getattr(model, 'dynamic_multimask_stability', False)})...",
            flush=True,
        )
    run_loss = 0.0
    updates = 0
    im_cursor = 0
    hq_cursor = 0

    while updates < args.steps:
        use_hq = (hq_ds is not None) and ((im_cursor + hq_cursor) % 3 == 2)
        if use_hq and hq_ds is not None:
            item = hq_ds[hq_cursor % len(hq_ds)]
            hq_cursor += 1
            rgb = item["image"]
            cache_id = item["id"]
        else:
            rel_p = imgs[im_cursor % len(imgs)]
            im_cursor += 1
            rgb = reader.read_rgb(rel_p)
            cache_id = rel_p

        m_sz = 4 * model.grid_size
        lb_rgb, (nh, nw), _ = letterbox_rgb(rgb, img_size=model.img_size)
        x_s, _, _ = preprocess_letterbox(rgb, img_size=model.img_size)
        x_s = x_s.unsqueeze(0).to(device, non_blocking=non_block)
        nh56, nw56 = max(2, round(nh / 16.0)), max(2, round(nw / 16.0))
        nh112, nw112 = max(2, round(nh / 8.0)), max(2, round(nw / 8.0))
        nh224, nw224 = max(2, round(nh / 4.0)), max(2, round(nw / 4.0))

        with torch.no_grad():
            xs_cached = teacher_cache.get(cache_id)
            with _amp_ctx(device, amp_dtype):
                if xs_cached is not None:
                    bb_out_int = reconstruct_teacher_from_trunk_feat(sam3, xs_cached.to(device, non_blocking=non_block))
                    stt = {
                        "original_height": int(lb_rgb.shape[0]),
                        "original_width": int(lb_rgb.shape[1]),
                        "backbone_out": bb_out_int,
                    }
                else:
                    stt = proc.set_image(Image.fromarray(lb_rgb))
                t_sam2 = [f.float() for f in stt["backbone_out"]["sam2_backbone_out"]["backbone_fpn"]]
                t_emb2_ref = t_sam2[2] + no_mem.float()
                rollouts = sample_teacher_interactive_proposals(
                    sam3=sam3,
                    stt=stt,
                    nh=nh,
                    nw=nw,
                    nh224=nh224,
                    nw224=nw224,
                    m_sz=m_sz,
                    rng=rng,
                    device=device,
                    max_proposals=1 if use_hq else 2,
                    grid_side=prop_grid_side,
                    iou_thr=prop_iou_thr,
                    min_area_224=17,
                )

            local_has_prop = 1 if rollouts else 0
            skip_local_backward = False
            if world_size > 1 and dist.is_available() and dist.is_initialized():
                any_prop = torch.tensor([local_has_prop], dtype=torch.int32, device=device)
                dist.all_reduce(any_prop, op=dist.ReduceOp.SUM)
                if int(any_prop.item()) == 0:
                    continue
                skip_local_backward = local_has_prop == 0
            elif local_has_prop == 0:
                continue

            if not skip_local_backward:
                with _student_ctx(device, amp_dtype, use_student_amp):
                    bb = model.trunk(x_s if use_student_amp else x_s.float())
                    p2_mid, fpn2 = model.neck.encode_p2(bb)

        loss = torch.tensor(0.0, device=device)
        if not skip_local_backward:
            with _student_ctx(device, amp_dtype, use_student_amp):
                emb2, hr_feats = model.neck.encode_interactive(bb, p2_mid, fpn2)
            hr0, hr1 = hr_feats
            with _fp32_ctx(device):
                loss = 0.25 * (
                    valid_feature_kd_loss(emb2, t_emb2_ref, [(nh56, nw56)], pad_weight=0.25)
                    + 0.5 * valid_feature_kd_loss(hr1, t_sam2[1], [(nh112, nw112)], pad_weight=0.10)
                    + 0.5 * valid_feature_kd_loss(hr0, t_sam2[0], [(nh224, nw224)], pad_weight=0.10)
                )

            loss_int = torch.tensor(0.0, device=device)
            n_r = 0
            for tgt_bin, tgt_box_896 in rollouts:
                tgt_np = (tgt_bin[:nh224, :nw224] > 0.5).cpu().numpy()
                if int(tgt_np.sum()) < 4:
                    continue
                _, ix1, iy1 = _sample_dt_peak(tgt_np, rng, top_frac=0.65)
                px1, py1 = float(ix1) * 4.0 + 2.0, float(iy1) * 4.0 + 2.0
                clicked_yx = {(iy1, ix1)}
                pts_list, lbl_list = [[px1, py1]], [1]

                with torch.no_grad(), _amp_ctx(device, amp_dtype):
                    tm1_np, ti1_np, tl1_np = sam3.predict_inst(stt, point_coords=np.array(pts_list, dtype=np.float32), point_labels=np.array(lbl_list, dtype=np.int32), multimask_output=True, return_logits=True)
                    tm1_224 = F.interpolate(torch.from_numpy(tm1_np).float().to(device).unsqueeze(0), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
                    ti1_t = torch.from_numpy(ti1_np).float().to(device).unsqueeze(0)
                    slot_ious = compute_actual_iou(tm1_224, tgt_bin.view(1, 1, m_sz, m_sz).expand_as(tm1_224), nh224, nw224)[0]
                    t_best1 = int(slot_ious.argmax().item())
                    t_lowres = tl1_np[t_best1 : t_best1 + 1]
                    tgt_err = tgt_bin if float(slot_ious[t_best1].item()) >= 0.45 else (tm1_224[0, t_best1] > 0.0).float()

                with _student_ctx(device, amp_dtype, use_student_amp):
                    sm1, si1 = model.decode_interactive(emb2, hr_feats, points=(torch.tensor([pts_list], device=device), torch.tensor([lbl_list], device=device, dtype=torch.int64)), multimask_output=True)
                with _fp32_ctx(device):
                    t1_bin = (tm1_224 > 0.0).float()
                    s1_iou = compute_actual_iou(sm1, t1_bin, nh224, nw224)
                    loss_int = loss_int + valid_mask_loss(sm1, tm1_224, t1_bin, nh224, nw224) + 0.5 * F.mse_loss(si1.float(), 0.5 * s1_iou + 0.5 * ti1_t)

                s_best1 = int(si1[0].argmax().item())
                cur_s_logits = sm1[:, s_best1 : s_best1 + 1].detach()

                for _ in (2, 3):
                    px_c, py_c, lbl_c = sample_error_click(tgt_err, cur_s_logits[0, 0].float(), nh224, nw224, rng, (px1, py1), clicked_yx=clicked_yx)
                    pts_list.append([px_c, py_c])
                    lbl_list.append(lbl_c)
                    with torch.no_grad(), _amp_ctx(device, amp_dtype):
                        tmc_np, tic_np, tlc_np = sam3.predict_inst(stt, point_coords=np.array(pts_list, dtype=np.float32), point_labels=np.array(lbl_list, dtype=np.int32), mask_input=t_lowres, multimask_output=False, return_logits=True)
                        tmc_224 = F.interpolate(torch.from_numpy(tmc_np).float().to(device).unsqueeze(0), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
                        tic_t = torch.from_numpy(tic_np).float().to(device).unsqueeze(0)
                        t_lowres = tlc_np

                    with _student_ctx(device, amp_dtype, use_student_amp):
                        smc, sic = model.decode_interactive(emb2, hr_feats, points=(torch.tensor([pts_list], device=device), torch.tensor([lbl_list], device=device, dtype=torch.int64)), mask_input=cur_s_logits, multimask_output=False)
                    with _fp32_ctx(device):
                        tc_bin = (tmc_224 > 0.0).float()
                        sc_iou = compute_actual_iou(smc, tc_bin, nh224, nw224)
                        prev_v = (cur_s_logits[0, 0, :nh224, :nw224] > 0.0).float()
                        tc_v = tc_bin[0, 0, :nh224, :nw224]
                        err_m = prev_v != tc_v
                        err_bce = F.binary_cross_entropy_with_logits(smc[0, 0, :nh224, :nw224].float()[err_m], tc_v[err_m]) if err_m.any() else 0.0
                        loss_int = loss_int + 0.90 * (
                            valid_mask_loss(smc, tmc_224, tc_bin, nh224, nw224)
                            + 0.50 * err_bce
                            + 0.35 * valid_dice_only(smc, tc_bin, nh224, nw224)
                            + 0.25 * F.mse_loss(sic.float(), 0.5 * sc_iou + 0.5 * tic_t)
                        )
                    cur_s_logits = smc.detach()

                # Supervise ALL 4 box mask slots (`slot 0` AND `slots 1..3`) so both `multimask_output=False` and `True` excel!
                with torch.no_grad(), _amp_ctx(device, amp_dtype):
                    tb0_np, ti0_np, _ = sam3.predict_inst(stt, box=tgt_box_896.cpu().numpy()[None, :], multimask_output=False, return_logits=True)
                    tb3_np, ti3_np, _ = sam3.predict_inst(stt, box=tgt_box_896.cpu().numpy()[None, :], multimask_output=True, return_logits=True)
                    tbm_all = F.interpolate(torch.from_numpy(np.concatenate([tb0_np, tb3_np], axis=0)).float().to(device).unsqueeze(0), size=(m_sz, m_sz), mode="bilinear", align_corners=False)
                    tbi_all = torch.from_numpy(np.concatenate([ti0_np, ti3_np], axis=0)).float().to(device).unsqueeze(0)

                with _student_ctx(device, amp_dtype, use_student_amp):
                    sb0, si0 = model.decode_interactive(emb2, hr_feats, boxes=tgt_box_896.unsqueeze(0), multimask_output=False)
                    sb3, si3 = model.decode_interactive(emb2, hr_feats, boxes=tgt_box_896.unsqueeze(0), multimask_output=True)
                with _fp32_ctx(device):
                    sbm_all = torch.cat([sb0, sb3], dim=1)
                    sbi_all = torch.cat([si0, si3], dim=1)
                    tb_bin = (tbm_all > 0.0).float()
                    sb_iou = compute_actual_iou(sbm_all, tb_bin, nh224, nw224)
                    loss_int = loss_int + 0.85 * (valid_mask_loss(sbm_all, tbm_all, tb_bin, nh224, nw224) + 0.25 * F.mse_loss(sbi_all.float(), 0.5 * sb_iou + 0.5 * tbi_all))
                n_r += 1

            if n_r > 0:
                with _fp32_ctx(device):
                    loss = loss + loss_int / float(n_r)

        _backward_and_step(loss, opt, scaler, trainable, device, world_size, skip_backward=skip_local_backward)
        sched.step()
        run_loss += float(loss.item())
        updates += 1

        if rank == 0 and (updates % 200 == 0 or updates == args.steps):
            denom = 200.0 if updates % 200 == 0 else float(updates % 200)
            print(f"[interactive] Update {updates}/{args.steps} | lr={sched.get_last_lr()[0]:.2e} | loss={run_loss / denom:.4f}", flush=True)
            run_loss = 0.0

        if rank == 0 and args.save_every > 0 and updates % args.save_every == 0 and updates < args.steps:
            save_student_ckpt(model, _step_ckpt_path(args.out_ckpt, updates), {"phase": "interactive", "steps": updates})

    if rank == 0:
        save_student_ckpt(model, args.out_ckpt, {"phase": "interactive", "steps": args.steps})


def build_arg_parser() -> argparse.ArgumentParser:
    default_workers = 4 if (os.name == "posix" and os.uname().sysname == "Linux" and torch.cuda.is_available()) else 0
    default_student_amp = torch.cuda.is_available()
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", type=str, default="", choices=("", "pyramid", "grounding", "interactive"))
    parser.add_argument("--backbone", type=str, default="efficientvit_l1", choices=("efficientvit_l1", "convnext_base_w"))
    parser.add_argument("--neck_variant", type=str, default="dual", choices=("dual", "shared_lite"))
    parser.add_argument("--img_size", type=int, default=896)
    parser.add_argument("--num_dec_layers", type=int, default=6, help="DETR decoder layer count when building from scratch (default 6; 4 for 6E/4D)")
    parser.add_argument("--data_dir", type=str, default=AUTO_DATA_DIR)
    parser.add_argument("--repos_dir", type=str, default=AUTO_REPOS_DIR)
    parser.add_argument("--init_ckpt", type=str, default="", help="Student checkpoint from previous phase")
    parser.add_argument("--warmstart_v2_ckpt", type=str, default="", help="Optional v2 checkpoint to warm-start EfficientViT-L1 + shared neck")
    parser.add_argument("--text_ckpt", type=str, default=os.path.join(AUTO_DATA_DIR, "checkpoints/v2/text_12l_svd192_v2.pt"))
    parser.add_argument("--out_ckpt", type=str, default="")
    parser.add_argument("--resume_state", type=str, default="")
    parser.add_argument("--save_state", type=str, default="")
    parser.add_argument("--save_every", type=int, default=0, help="Save intermediate <out_stem>_step<k>.pt every N steps (0=disabled)")
    parser.add_argument("--num_workers", type=int, default=default_workers, help="DataLoader CPU prefetch workers (default 4 on Linux/CUDA, 0 fallback)")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--start_step", type=int, default=0)
    parser.add_argument("--end_step", type=int, default=3000)
    parser.add_argument("--total_schedule_steps", type=int, default=3000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--prompts_per_image", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--fusion_kd_weight", type=float, default=0.35)
    parser.add_argument("--exemplar_every", type=int, default=2)
    parser.add_argument("--only_concept_highres", action="store_true")
    parser.add_argument("--only_seg_head", action="store_true")
    parser.add_argument("--enable_padding_mask", action="store_true")
    parser.add_argument("--freeze_bn", action="store_true", help="Freeze BatchNorm2d running stats in vision trunk during training")
    parser.add_argument("--dynamic_multimask_stability", action="store_true", help="Enable MaskDecoder dynamic_multimask_via_stability (default False everywhere)")
    parser.add_argument("--teacher_cache_dir", type=str, default="", help="Directory of precomputed FP16 SAM 3 xs[-1] (1024, 72, 72) shards/files")
    parser.add_argument("--build_teacher_cache", action="store_true", help="Precompute FP16 SAM 3 xs[-1] shards into --teacher_cache_dir across 1..N GPUs and exit")
    parser.add_argument("--cache_max_images", type=int, default=0, help="Max train2017 images to precompute in --build_teacher_cache (0 = all)")
    parser.add_argument("--cache_shard_size", type=int, default=128, help="Images per uncompressed zip shard in --build_teacher_cache")
    parser.add_argument("--student_amp", dest="student_amp", action="store_true", default=default_student_amp, help="Enable AMP + GradScaler on student forward (default True on CUDA)")
    parser.add_argument("--no_student_amp", dest="student_amp", action="store_false", help="Disable AMP on student forward (run student in FP32)")
    parser.add_argument("--tune_readout", action="store_true", help="Unfreeze DETR presence_token* + dot_prod_scoring at 0.15x lr with L2 anchor")
    parser.add_argument("--readout_anchor_w", type=float, default=100.0, help="L2 anchor weight on tuned DETR readout params: w * mean((theta - theta_init)**2)")
    parser.add_argument("--vocab_file", type=str, default="", help="Optional standalone .txt or .json concept phrase list (default: built-in curated zero-label vocabulary)")
    parser.add_argument("--vocab_pool_size", type=int, default=8, help="Candidate phrases scored per unlabeled image by SAM 3 teacher before selecting --prompts_per_image prompts")
    parser.add_argument("--proposal_grid_side", type=int, default=3, help="Grid side (GxG points) for automatic SAM 3 teacher proposals in --phase interactive")
    parser.add_argument("--proposal_iou_thr", type=float, default=0.85, help="Minimum SAM 3 teacher predicted IoU (> thr) for automatic interactive proposals")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.build_teacher_cache:
        if not args.teacher_cache_dir:
            parser.error("--build_teacher_cache requires --teacher_cache_dir")
    else:
        if not args.phase:
            parser.error("the following arguments are required: --phase")
        if not args.out_ckpt:
            parser.error("the following arguments are required: --out_ckpt")

    os.environ["HF_HUB_OFFLINE"] = "1"
    data_dir = Path(args.data_dir)
    os.environ["HF_HOME"] = str(data_dir / "checkpoints" / "openclip_cache")
    ensure_repo_paths(args.repos_dir)

    rank, _local_rank, world_size, device = init_distributed()
    amp_dtype = torch.bfloat16 if (str(device).startswith("cuda") and cuda_supports_hw_bf16()) else torch.float16

    try:
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        sam3 = build_sam3_image_model(
            checkpoint_path=str(data_dir / "checkpoints" / "sam3.pt"),
            load_from_HF=False, device=device, eval_mode=True,
            enable_segmentation=True, enable_inst_interactivity=True,
        ).to(device).eval()
        reset_leaked_cuda_autocast()
        for p in sam3.parameters():
            p.requires_grad_(False)
        proc = Sam3Processor(sam3, device=device, confidence_threshold=0.35)

        if args.build_teacher_cache:
            build_teacher_cache(args, sam3, proc, data_dir, device, amp_dtype, rank=rank, world_size=world_size)
            return

        if args.init_ckpt and Path(args.init_ckpt).exists():
            model, ck_init = load_student_model(args.init_ckpt, repos_dir=args.repos_dir, device=device, eval_mode=False)
            model.use_padding_mask = bool(args.enable_padding_mask)
            dms = bool(ck_init.get("dynamic_multimask_stability", getattr(model, "dynamic_multimask_stability", False)))
            model.dynamic_multimask_stability = dms
            model.mask_decoder.dynamic_multimask_via_stability = dms
        else:
            t_rank, t_layers, t_loops = _infer_text_ckpt_arch(args.text_ckpt)
            init_kw: dict[str, Any] = {
                "backbone_name": args.backbone,
                "img_size": args.img_size,
                "neck_variant": args.neck_variant,
                "num_dec_layers": int(args.num_dec_layers),
                "text_rank": t_rank,
                "text_layers": t_layers,
                "use_padding_mask": bool(args.enable_padding_mask),
                "repos_dir": args.repos_dir,
            }
            if "text_loops" in inspect.signature(SAM3StudentModel.__init__).parameters:
                init_kw["text_loops"] = t_loops
            model = SAM3StudentModel(**init_kw)
            if t_loops != 1 and getattr(model.text_encoder, "num_loops", 1) != t_loops:
                model.text_encoder = type(model.text_encoder)(rank=t_rank, num_layers=t_layers, num_loops=t_loops)
            copy_sam3_pretrained_heads(model, sam3, args.text_ckpt, args=args)
            init_vision_trunk(model, data_dir, warmstart_v2_ckpt=args.warmstart_v2_ckpt)
            model = model.to(device)

        if args.dynamic_multimask_stability:
            model.dynamic_multimask_stability = True
            model.mask_decoder.dynamic_multimask_via_stability = True

        broadcast_model_state(model, world_size)

        if args.phase == "pyramid":
            run_phase_pyramid(args, model, sam3, proc, data_dir, device, amp_dtype, rank=rank, world_size=world_size)
        elif args.phase == "grounding":
            run_phase_grounding(args, model, sam3, proc, data_dir, device, amp_dtype, rank=rank, world_size=world_size)
        else:
            run_phase_interactive(args, model, sam3, proc, data_dir, device, amp_dtype, rank=rank, world_size=world_size)
    finally:
        if world_size > 1 and dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
