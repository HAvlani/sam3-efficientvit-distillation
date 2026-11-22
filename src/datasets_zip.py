"""Zero-inode Zip-backed dataset loaders for COCO 2017 and HQSeg-44K."""
from __future__ import annotations

from collections import defaultdict
import io
import json
import os
from pathlib import Path
import random
from typing import Any
import zipfile

import numpy as np
from PIL import Image
from pycocotools import mask as mask_util
from torch.utils.data import Dataset

from metrics import mask_to_bbox_xyxy

Image.MAX_IMAGE_PIXELS = None


def decode_coco_ann_mask(ann: dict[str, Any], h: int, w: int) -> np.ndarray | None:
    """Decode COCO polygon or RLE segmentation annotation into a boolean (H, W) mask."""
    seg = ann.get("segmentation", None)
    if not seg:
        return None
    try:
        if isinstance(seg, list):
            if len(seg) == 0:
                return None
            rles = mask_util.frPyObjects(seg, h, w)
            rle = mask_util.merge(rles)
        elif isinstance(seg, dict) and isinstance(seg.get("counts"), list):
            rle = mask_util.frPyObjects(seg, h, w)
        elif isinstance(seg, dict):
            rle = seg
        else:
            return None
        m = mask_util.decode(rle) > 0
        if m.ndim == 3:
            m = np.any(m, axis=2)
        return m
    except Exception:
        return None


class LazyZipReader:
    """Process-safe lazy ZipFile reader (opens one handle per PID to work cleanly with DataLoader workers)."""

    def __init__(self, zip_path: str | Path):
        self.zip_path = str(zip_path)
        self._zf: zipfile.ZipFile | None = None
        self._pid: int | None = None

    def _get_zf(self) -> zipfile.ZipFile:
        pid = os.getpid()
        if self._zf is None or self._pid != pid:
            if self._zf is not None:
                try:
                    self._zf.close()
                except Exception:
                    pass
            self._zf = zipfile.ZipFile(self.zip_path, "r")
            self._pid = pid
        return self._zf

    def namelist(self) -> list[str]:
        return self._get_zf().namelist()

    def read_rgb(self, member: str) -> np.ndarray:
        raw = self._get_zf().read(member)
        with Image.open(io.BytesIO(raw)) as im:
            return np.array(im.convert("RGB"), dtype=np.uint8)

    def read_pil_rgb(self, member: str) -> Image.Image:
        raw = self._get_zf().read(member)
        im = Image.open(io.BytesIO(raw))
        return im.convert("RGB")

    def read_mask(self, member: str) -> np.ndarray:
        raw = self._get_zf().read(member)
        with Image.open(io.BytesIO(raw)) as im:
            arr = np.array(im.convert("L"), dtype=np.uint8)
        return arr > 127


class COCOZipValDataset(Dataset):
    """COCO 2017 val dataset backed directly by val2017.zip, grouped per image."""

    def __init__(
        self,
        val_zip_path: str | Path,
        instances_json_path: str | Path,
        vitdet_json_path: str | Path | None = None,
        max_images: int | None = None,
    ):
        self.reader = LazyZipReader(val_zip_path)
        with open(instances_json_path, "r") as f:
            coco = json.load(f)

        self.img_info = {img["id"]: img for img in coco["images"]}
        anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in coco["annotations"]:
            if ann.get("iscrowd", 0) == 0 and ann.get("area", 0) > 0:
                anns_by_img[ann["image_id"]].append(ann)

        dets_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        if vitdet_json_path is not None and os.path.exists(vitdet_json_path):
            with open(vitdet_json_path, "r") as f:
                dets = json.load(f)
            for d in dets:
                dets_by_img[d["image_id"]].append(d)

        members = set(self.reader.namelist())
        self.records = []
        for img_id in sorted(self.img_info.keys()):
            fname = self.img_info[img_id]["file_name"]
            member = f"val2017/{fname}" if f"val2017/{fname}" in members else fname
            if member not in members:
                continue
            self.records.append(
                {
                    "image_id": img_id,
                    "member": member,
                    "height": self.img_info[img_id]["height"],
                    "width": self.img_info[img_id]["width"],
                    "anns": anns_by_img.get(img_id, []),
                    "dets": dets_by_img.get(img_id, []),
                }
            )
        if max_images is not None:
            self.records = self.records[:max_images]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        image = self.reader.read_rgb(rec["member"])
        return {
            "image_id": rec["image_id"],
            "image": image,
            "height": rec["height"],
            "width": rec["width"],
            "anns": rec["anns"],
            "dets": rec["dets"],
        }


def index_hqseg_zip_splits(
    dis_zip_path: str | Path,
    thin_zip_path: str | Path,
    cascade_zip_path: str | Path | None = None,
) -> dict[str, list[tuple[str, str, str]]]:
    """
    Auto-index image/mask pairs inside HQSeg-44K zip archives without extracting!
    Returns dict mapping split_name -> list of (zip_path, img_member, mask_member).
    Eval splits: 'DIS-VD', 'COIFT', 'HRSOD-TE', 'ThinObject5K-TE'
    Train splits: 'HQSeg-Train'
    """
    splits: dict[str, list[tuple[str, str, str]]] = defaultdict(list)

    def _pair_by_stem(zip_path: str, names: list[str], img_filter, mask_filter) -> list[tuple[str, str, str]]:
        imgs = {}
        masks = {}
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

    # 1. DIS5K.zip: contains DIS-VD (eval) and DIS-TR, DIS-TE1..4
    if os.path.exists(dis_zip_path):
        zp = str(dis_zip_path)
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
        splits["DIS-VD"] = _pair_by_stem(
            zp,
            [n for n in names if "DIS-VD/" in n],
            lambda n, low: "/im/" in low and low.endswith((".jpg", ".jpeg", ".png")),
            lambda n, low: "/gt/" in low and low.endswith(".png"),
        )
        for tr_sub in ["DIS-TR/"]:
            splits["HQSeg-Train"].extend(
                _pair_by_stem(
                    zp,
                    [n for n in names if tr_sub in n],
                    lambda n, low: "/im/" in low and low.endswith((".jpg", ".jpeg", ".png")),
                    lambda n, low: "/gt/" in low and low.endswith(".png"),
                )
            )

    # 2. thin_object_detection.zip: contains COIFT, HRSOD, ThinObject5K
    if os.path.exists(thin_zip_path):
        zp = str(thin_zip_path)
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()

        # COIFT (all eval)
        coift_names = [n for n in names if "COIFT/" in n]
        splits["COIFT"] = _pair_by_stem(
            zp,
            coift_names,
            lambda n, low: ("/imgs/" in low or "/images/" in low or "/im/" in low)
            and low.endswith((".jpg", ".jpeg", ".png")),
            lambda n, low: ("/masks/" in low or "/gt/" in low) and low.endswith(".png"),
        )

        # HRSOD (in sam-hq-training/thin_object_detection.zip: HRSOD/images & HRSOD/masks_max255)
        hrsod_names = [n for n in names if "HRSOD/" in n]
        if hrsod_names:
            splits["HQSeg-Train"].extend(
                _pair_by_stem(
                    zp,
                    hrsod_names,
                    lambda n, low: "/images/" in low and low.endswith((".jpg", ".jpeg", ".png")),
                    lambda n, low: "/masks" in low and low.endswith(".png"),
                )
            )

        # ThinObject5K: ThinObject5K/images_test & masks_test vs images_train & masks_train
        thin_names = [n for n in names if "ThinObject5K/" in n]
        if thin_names:
            splits["ThinObject5K-TE"] = _pair_by_stem(
                zp,
                [n for n in thin_names if "_test/" in n],
                lambda n, low: "/images_test/" in low and low.endswith((".jpg", ".jpeg", ".png")),
                lambda n, low: "/masks_test/" in low and low.endswith(".png"),
            )
            splits["HQSeg-Train"].extend(
                _pair_by_stem(
                    zp,
                    [n for n in thin_names if "_train/" in n],
                    lambda n, low: "/images_train/" in low and low.endswith((".jpg", ".jpeg", ".png")),
                    lambda n, low: "/masks_train/" in low and low.endswith(".png"),
                )
            )

    # 3. cascade_psp.zip (train datasets: ECSSD, FSS-1000, MSRA_10K, DUT-OMRON)
    if cascade_zip_path is not None and os.path.exists(cascade_zip_path):
        zp = str(cascade_zip_path)
        with zipfile.ZipFile(zp, "r") as zf:
            names = [n for n in zf.namelist() if not n.endswith("/") and "__MACOSX" not in n]
        # Pair files sharing parent+stem with .jpg vs .png inside cascade_psp
        jpgs = {}
        pngs = {}
        for n in names:
            low = n.lower()
            key = str(Path(n).parent / Path(n).stem)
            if low.endswith((".jpg", ".jpeg")):
                jpgs[key] = n
            elif low.endswith(".png"):
                pngs[key] = n
        for k in sorted(set(jpgs.keys()) & set(pngs.keys())):
            splits["HQSeg-Train"].append((zp, jpgs[k], pngs[k]))

    return dict(splits)


class HQSegZipDataset(Dataset):
    """Dataset over (zip_path, img_member, mask_member) pairs with lazy per-worker ZipFile handles."""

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
        bbox = mask_to_bbox_xyxy(gt_mask)
        return {
            "id": f"{Path(zp).stem}:{img_m}",
            "image": image,
            "gt_mask": gt_mask,
            "bbox": bbox,
        }


def build_50k_distill_manifest(
    data_dir: str | Path,
    target_total: int = 50000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Build deterministic ~50K training manifest combining:
      1) HQSeg-44K training pairs (fine-grained thin structures & complex boundaries)
      2) COCO 2017 train images with >=1 valid instance annotation (everyday multi-object scenes)
    Returns list of manifest dicts pointing into .zip archives (zero loose files!).
    """
    data_dir = Path(data_dir)
    ds_dir = data_dir / "datasets"
    rng = random.Random(seed)

    manifest: list[dict[str, Any]] = []

    # 1. Include up to 15,000 HQSeg-Train fine-grained images
    hq_splits = index_hqseg_zip_splits(
        ds_dir / "DIS5K.zip",
        ds_dir / "thin_object_detection.zip",
        ds_dir / "cascade_psp.zip",
    )
    hq_train = hq_splits.get("HQSeg-Train", [])
    rng.shuffle(hq_train)
    hq_keep = hq_train[: min(15000, len(hq_train))]
    for zp, img_m, msk_m in hq_keep:
        manifest.append(
            {
                "source": "hqseg",
                "zip_path": zp,
                "img_member": img_m,
                "mask_member": msk_m,
            }
        )

    # 2. Fill remaining up to target_total from COCO train2017.zip
    coco_zip = ds_dir / "train2017.zip"
    coco_json = ds_dir / "annotations" / "instances_train2017.json"
    if coco_zip.exists() and coco_json.exists():
        with open(coco_json, "r") as f:
            coco = json.load(f)
        img_info = {im["id"]: im for im in coco["images"]}
        anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in coco["annotations"]:
            if ann.get("iscrowd", 0) == 0 and ann.get("area", 0) >= 64:
                # Keep compact bbox + segmentation info for prompt sampling
                anns_by_img[ann["image_id"]].append(
                    {
                        "bbox": ann["bbox"],
                        "area": ann["area"],
                        "segmentation": ann["segmentation"],
                    }
                )
        with zipfile.ZipFile(coco_zip, "r") as zf:
            members = set(zf.namelist())

        valid_ids = [
            iid
            for iid in sorted(anns_by_img.keys())
            if iid in img_info and f"train2017/{img_info[iid]['file_name']}" in members
        ]
        rng.shuffle(valid_ids)
        need = max(0, target_total - len(manifest))
        for iid in valid_ids[:need]:
            info = img_info[iid]
            # Keep up to 8 largest/diverse annotations per image so manifest stays lightweight
            anns = sorted(anns_by_img[iid], key=lambda a: a["area"], reverse=True)[:8]
            manifest.append(
                {
                    "source": "coco",
                    "image_id": iid,
                    "zip_path": str(coco_zip),
                    "img_member": f"train2017/{info['file_name']}",
                    "height": info["height"],
                    "width": info["width"],
                    "anns": anns,
                }
            )

    rng.shuffle(manifest)
    return manifest
