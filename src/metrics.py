"""Evaluation metrics (IoU, Boundary IoU) and interactive distance-transform Clicker."""
from __future__ import annotations

import cv2
import numpy as np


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
    mask_u8 = (np.asarray(mask, dtype=bool)).astype(np.uint8)
    h, w = mask_u8.shape
    img_diag = float(np.sqrt(h * h + w * w))
    dilation = max(1, int(round(dilation_ratio * img_diag)))
    # Pad by 1px with zeros so object boundaries touching image edges erode properly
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
                # Fallback if prediction is already exact
                _, x, y = self._max_dt_point(self.gt_mask)
                label = 1

        self.coords.append((float(x), float(y)))
        self.labels.append(int(label))
        # Prevent re-clicking the exact same pixel neighborhood
        y0, y1 = max(0, y - 2), min(self.h, y + 3)
        x0, x1 = max(0, x - 2), min(self.w, x + 3)
        self._not_clicked[y0:y1, x0:x1] = False

        return np.array(self.coords, dtype=np.float32), np.array(self.labels, dtype=np.int32)
