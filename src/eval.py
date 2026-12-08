"""Evaluation script for EfficientViT-SAM3: COCO Interactive, HQSeg-44K, COCO Concept, and hardware latency."""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from model import (
    AUTO_DATA_DIR, AUTO_REPOS_DIR, LazyZipReader, SAM3StudentPredictor,
    boxes_lb_to_orig_xyxy, unpack_grounding_outputs, unpad_mask_logits,
)

Image.MAX_IMAGE_PIXELS = None
ROOT_DIR = Path(__file__).resolve().parent.parent


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    u = float(np.logical_or(pred, gt).sum())
    return float(np.logical_and(pred, gt).sum()) / u if u > 0.0 else 0.0


def boundary_iou(pred: np.ndarray, gt: np.ndarray, ratio: float = 0.02) -> float:
    d = max(1, int(round(ratio * np.hypot(*gt.shape))))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
    bnd = lambda m: (m.astype(np.uint8) - cv2.erode(m.astype(np.uint8), k)) > 0
    return mask_iou(bnd(pred), bnd(gt))


def next_error_click(gt: np.ndarray, pred: np.ndarray | None) -> tuple[list[float], int]:
    h, w = gt.shape
    fn, fp = (gt, np.zeros_like(gt)) if pred is None else (gt & (~pred), (~gt) & pred)
    def _peak(reg):
        if not reg.any():
            return 0.0, w * 0.5, h * 0.5
        dt = cv2.distanceTransform(np.pad(reg.astype(np.uint8), 1), cv2.DIST_L2, 0)[1 : h + 1, 1 : w + 1]
        y, x = divmod(int(np.argmax(dt)), w)
        return float(dt[y, x]), float(x), float(y)
    d_fn, fx, fy = _peak(fn)
    d_fp, bx, by = _peak(fp)
    return ([fx, fy], 1) if (d_fn >= d_fp and d_fn > 0.0) else ([bx, by], 0)


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _resolve_file(data_dir: Path, *rel_cands: str) -> Path | None:
    for rel in rel_cands:
        for base in (data_dir, data_dir / "datasets"):
            if (p := base / rel).exists():
                return p
    return None


def eval_interactive_items(pred_api: SAM3StudentPredictor, items: list[tuple[np.ndarray, list[np.ndarray]]], compute_biou: bool = False) -> dict[str, float]:
    m1, m1_o3, m2, m3, mbox, b3, bbox = [], [], [], [], [], [], []
    for rgb, gt_masks in items:
        pred_api.set_image(rgb)
        for gt in gt_masks:
            if gt.sum() < 4:
                continue
            pts, lbls, cur, lr = [], [], None, None
            for step in range(3):
                pt, lb = next_error_click(gt, cur)
                pts.append(pt)
                lbls.append(lb)
                if step == 0:
                    all_m, _, best, lr = pred_api.predict_points(np.array(pts, np.float32), np.array(lbls, np.int64), multimask_output=True, return_all_masks=True)
                    cur = all_m[best]
                    m1.append(mask_iou(cur, gt))
                    m1_o3.append(max(mask_iou(all_m[k], gt) for k in range(len(all_m))))
                else:
                    cur, _, lr = pred_api.predict_points(np.array(pts, np.float32), np.array(lbls, np.int64), mask_input=lr, multimask_output=False)
                    (m2 if step == 1 else m3).append(mask_iou(cur, gt))
                    if step == 2 and compute_biou:
                        b3.append(boundary_iou(cur, gt))
            ys, xs = np.nonzero(gt)
            bm, _ = pred_api.predict_box(np.array([xs.min(), ys.min(), xs.max() + 1.0, ys.max() + 1.0], np.float32))
            mbox.append(mask_iou(bm, gt))
            if compute_biou:
                bbox.append(boundary_iou(bm, gt))
    out = {"n_instances": len(m1), **{k: round(100.0 * float(np.mean(v)), 2) if v else 0.0 for k, v in (("1c_miou", m1), ("1c_oracle3", m1_o3), ("2c_miou", m2), ("3c_miou", m3), ("box_miou", mbox))}}
    if compute_biou and b3:
        out.update({"3c_biou": round(100.0 * float(np.mean(b3)), 2), "box_biou": round(100.0 * float(np.mean(bbox)), 2)})
    return out


def load_coco_interactive_items(data_dir: Path, max_imgs: int = 1000, seed: int = 42) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    ann = _resolve_file(data_dir, "annotations/instances_val2017.json")
    zp = _resolve_file(data_dir, "val2017.zip")
    if ann is None or zp is None:
        return []
    coco, reader = COCO(str(ann)), LazyZipReader(zp)
    img_ids = sorted(coco.getImgIds())
    random.Random(seed).shuffle(img_ids)
    items = []
    for iid in img_ids[:max_imgs]:
        anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=iid)) if not a.get("iscrowd", 0)]
        if anns:
            items.append((reader.read_rgb(f"val2017/{coco.loadImgs(iid)[0]['file_name']}"), [coco.annToMask(a).astype(bool) for a in anns]))
    return items


def _pair_zip_split(reader: LazyZipReader, names: list[str], img_pred, mask_pred) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    imgs, masks = {}, {}
    for n in names:
        if n.endswith("/") or "__MACOSX" in n:
            continue
        low, stem = n.lower(), Path(n).stem
        if img_pred(low):
            imgs[stem] = n
        elif mask_pred(low):
            masks[stem] = n
    return [(reader.read_rgb(imgs[s]), [reader.read_mask(masks[s])]) for s in sorted(set(imgs) & set(masks))]


def load_hqseg_items(data_dir: Path) -> dict[str, list[tuple[np.ndarray, list[np.ndarray]]]]:
    """Load exact held-out HQSeg-44K splits (`COIFT`, `ThinObject5K-TE`, `DIS-VD`) without touching train splits."""
    splits: dict[str, list[tuple[np.ndarray, list[np.ndarray]]]] = {}
    if (dis_zp := _resolve_file(data_dir, "DIS5K.zip")) is not None:
        rd = LazyZipReader(dis_zp)
        vd = [n for n in rd.namelist() if "DIS-VD/" in n]
        if items := _pair_zip_split(rd, vd, lambda lo: "/im/" in lo and lo.endswith((".jpg", ".jpeg", ".png")), lambda lo: "/gt/" in lo and lo.endswith(".png")):
            splits["DIS-VD"] = items
    if (thin_zp := _resolve_file(data_dir, "thin_object_detection.zip")) is not None:
        rd = LazyZipReader(thin_zp)
        names = rd.namelist()
        coift = [n for n in names if "COIFT/" in n]
        if items := _pair_zip_split(rd, coift, lambda lo: any(t in lo for t in ("/imgs/", "/images/", "/im/")) and lo.endswith((".jpg", ".jpeg", ".png")), lambda lo: ("/masks/" in lo or "/gt/" in lo) and lo.endswith(".png")):
            splits["COIFT"] = items
        thin_te = [n for n in names if "ThinObject5K/" in n and "_test/" in n]
        if items := _pair_zip_split(rd, thin_te, lambda lo: "/images_test/" in lo and lo.endswith((".jpg", ".jpeg", ".png")), lambda lo: "/masks_test/" in lo and lo.endswith(".png")):
            splits["ThinObject5K-TE"] = items
    return splits


def _run_coco_eval(coco: COCO, res: list[dict[str, Any]], iou_type: str, img_ids: list[int]) -> dict[str, float]:
    if not res:
        return {"AP": 0.0, "AP50": 0.0, "AP_S": 0.0, "AP_L": 0.0}
    ev = COCOeval(coco, coco.loadRes(res), iou_type)
    ev.params.imgIds = img_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {"AP": round(100.0 * float(ev.stats[0]), 2), "AP50": round(100.0 * float(ev.stats[1]), 2), "AP_S": round(100.0 * float(ev.stats[3]), 2), "AP_L": round(100.0 * float(ev.stats[5]), 2)}


@torch.inference_mode()
def eval_coco_concept(pred_api: SAM3StudentPredictor, data_dir: Path, max_imgs: int = 500, threshold: float = 0.40) -> dict[str, Any]:
    """Evaluate COCO-80 Concept returning both standard ranked top-100 AP (Table 2) and thresholded AP."""
    ann = _resolve_file(data_dir, "annotations/instances_val2017.json")
    zp = _resolve_file(data_dir, "val2017.zip")
    if ann is None or zp is None:
        return {}
    coco, reader = COCO(str(ann)), LazyZipReader(zp)
    cats = coco.loadCats(coco.getCatIds())
    cat_names, cat_ids = [c["name"] for c in cats], [c["id"] for c in cats]
    img_ids = sorted(coco.getImgIds())
    random.Random(42).shuffle(img_ids)
    eval_ids = img_ids[:max_imgs]
    chunk_sz = 40 if pred_api._device.type == "cuda" else 16
    det_r, seg_r, det_t, seg_t = [], [], [], []
    for iid in eval_ids:
        pred_api.set_image(reader.read_rgb(f"val2017/{coco.loadImgs(iid)[0]['file_name']}"))
        (nh, nw), (oh, ow), s_sz = pred_api._state["lb_hw"], pred_api._state["orig_hw"], pred_api.model.img_size
        cfpn, cands, t_by_p, chunks = pred_api._get_concept_fpn(), [], {}, []
        for s_off in range(0, len(cat_names), chunk_sz):
            chunk = cat_names[s_off : s_off + chunk_sz]
            lf, lm = pred_api._encode_tokens(chunk)
            with pred_api._autocast():
                out, _ = pred_api.model.forward_grounding([pred_api._state["fpn2"]], lf, lm, valid_hw56=pred_api._state["hw56"], cached_dummy_geo=pred_api._state.get("dummy_geo"))
            if pred_api._state.get("dummy_geo") is None and "_dummy_geo" in out:
                pred_api._state["dummy_geo"] = out["_dummy_geo"]
            _, _, probs, boxes_n = unpack_grounding_outputs(out)
            chunks.append((s_off, out, probs))
            for loc_i in range(len(chunk)):
                p_idx, cid = s_off + loc_i, cat_ids[s_off + loc_i]
                b_xyxy = boxes_lb_to_orig_xyxy(boxes_n[loc_i], nh, nw, oh, ow, s_sz)
                p_np = probs[loc_i].float().cpu().numpy()
                top_q = np.argsort(-p_np)[:25]
                t_qs = set()
                for qi in top_q:
                    sc = float(p_np[qi])
                    if sc <= 0.01:
                        continue
                    x1, y1, x2, y2 = b_xyxy[qi]
                    bw, bh = float(x2 - x1), float(y2 - y1)
                    if bw <= 0.5 or bh <= 0.5:
                        continue
                    box_xywh = [float(x1), float(y1), bw, bh]
                    cands.append((sc, p_idx, int(qi), cid, box_xywh))
                    if sc > threshold:
                        t_qs.add(int(qi))
                        det_t.append({"image_id": iid, "category_id": cid, "bbox": box_xywh, "score": sc})
                if t_qs:
                    t_by_p[p_idx] = t_qs
        cands.sort(key=lambda z: z[0], reverse=True)
        top100 = cands[:100]
        for sc, _, _, cid, box_xywh in top100:
            det_r.append({"image_id": iid, "category_id": cid, "bbox": box_xywh, "score": sc})
        need: dict[int, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
        for _, p_idx, qi, _, _ in top100:
            need[p_idx // chunk_sz][p_idx % chunk_sz].add(qi)
        for p_idx, qset in t_by_p.items():
            need[p_idx // chunk_sz][p_idx % chunk_sz].update(qset)
        rle_map: dict[tuple[int, int], dict[str, Any]] = {}
        for ci, (s_off, out_c, probs_c) in enumerate(chunks):
            if ci not in need:
                continue
            loc_bis = sorted(need[ci])
            q_lists = [torch.tensor(sorted(need[ci][lb]), dtype=torch.long, device=pred_api.device) for lb in loc_bis]
            with pred_api._autocast():
                seg_list = pred_api.model.decode_concept_masks(cfpn, out_c, prompt_indices=loc_bis, query_indices=q_lists)["pred_masks_list"]
            for lb, qt, ml in zip(loc_bis, q_lists, seg_list):
                p_idx, cid = s_off + lb, cat_ids[s_off + lb]
                mb = unpad_mask_logits(ml, nh, nw, oh, ow, s_sz)
                for j, qi in enumerate(qt.tolist()):
                    rle = mask_utils.encode(np.asfortranarray(mb[j].astype(np.uint8)))
                    rle["counts"] = rle["counts"].decode("ascii")
                    rle_map[(p_idx, qi)] = rle
                    if qi in t_by_p.get(p_idx, ()):
                        seg_t.append({"image_id": iid, "category_id": cid, "segmentation": rle, "score": float(probs_c[lb, qi].item())})
        for sc, p_idx, qi, cid, _ in top100:
            seg_r.append({"image_id": iid, "category_id": cid, "segmentation": rle_map[(p_idx, qi)], "score": sc})
    return {
        "det_ranked_top100": _run_coco_eval(coco, det_r, "bbox", eval_ids),
        "seg_ranked_top100": _run_coco_eval(coco, seg_r, "segm", eval_ids),
        "det_t040": _run_coco_eval(coco, det_t, "bbox", eval_ids),
        "seg_t040": _run_coco_eval(coco, seg_t, "segm", eval_ids),
    }


@torch.inference_mode()
def bench_latency(pred_api: SAM3StudentPredictor, n_warm: int = 10, n_run: int = 30) -> dict[str, float]:
    ex_img = ROOT_DIR / "examples" / "street_multiconcept.jpg"
    rgb = np.asarray(Image.open(ex_img).convert("RGB"), dtype=np.uint8) if ex_img.exists() else np.zeros((480, 640, 3), np.uint8)
    h, w = rgb.shape[:2]
    pt, lb = np.array([[w * 0.5, h * 0.5]], np.float32), np.array([1], np.int64)
    def _time(fn) -> float:
        for _ in range(n_warm):
            fn()
        _sync(pred_api.device)
        t0 = time.perf_counter()
        for _ in range(n_run):
            fn()
        _sync(pred_api.device)
        return round(1000.0 * (time.perf_counter() - t0) / n_run, 2)
    def _text(ps: list[str]):
        pred_api.clear_text_cache()
        pred_api.set_image(rgb)
        pred_api.predict_text(ps, threshold=0.50)
    if str(pred_api.device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(pred_api.device)
    res = {
        "1click_ms": _time(lambda: (pred_api.set_image(rgb), pred_api.predict_points(pt, lb, multimask_output=True))),
        "1prompt_text_ms": _time(lambda: _text(["car"])),
        "4prompt_text_ms": _time(lambda: _text(["bicycle", "car", "traffic light", "umbrella"])),
    }
    pred_api.set_image(rgb)
    cfpn = pred_api._get_concept_fpn()
    lf, lm = pred_api._encode_tokens(["car"])
    with pred_api._autocast():
        out, _ = pred_api.model.forward_grounding([pred_api._state["fpn2"]], lf, lm, valid_hw56=pred_api._state["hw56"])
    for k_val in (1, 100):
        q_idx = [torch.arange(k_val, dtype=torch.long, device=pred_api.device)]
        def _run_mask(q=q_idx):
            with pred_api._autocast():
                return pred_api.model.decode_concept_masks(cfpn, out, prompt_indices=[0], query_indices=q)
        res[f"mask_head_k{k_val}_ms"] = _time(_run_mask)
    if str(pred_api.device).startswith("cuda"):
        res["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(pred_api.device) / (1024 * 1024), 1)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="EfficientViT-SAM3 Core Evaluation Suite")
    p.add_argument("--mode", default="full", choices=("dev", "full"))
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tag", default="efficientvit_sam3_136m")
    p.add_argument("--device", default=None)
    p.add_argument("--img_size", type=int, default=None)
    p.add_argument("--data_dir", default=AUTO_DATA_DIR)
    p.add_argument("--repos_dir", default=AUTO_REPOS_DIR)
    p.add_argument("--out_json", required=True)
    p.add_argument("--num_coco_imgs", type=int, default=500)
    p.add_argument("--num_interactive_imgs", type=int, default=1000)
    args = p.parse_args()
    pred_api = SAM3StudentPredictor.from_pretrained(args.ckpt, repos_dir=args.repos_dir, device=args.device, img_size=args.img_size)
    data_dir = Path(args.data_dir)
    n_int, n_con = (min(150, args.num_interactive_imgs), min(150, args.num_coco_imgs)) if args.mode == "dev" else (args.num_interactive_imgs, args.num_coco_imgs)
    results: dict[str, Any] = {"tag": args.tag, "ckpt": args.ckpt, "device": pred_api.device, "img_size": pred_api.model.img_size, "latency": bench_latency(pred_api)}
    if coco_int := load_coco_interactive_items(data_dir, max_imgs=n_int):
        results["coco_interactive"] = eval_interactive_items(pred_api, coco_int)
    if hq := load_hqseg_items(data_dir):
        hq_res = {k: eval_interactive_items(pred_api, v, compute_biou=True) for k, v in hq.items()}
        keys = [k for k in next(iter(hq_res.values())) if k != "n_instances"]
        hq_res["HQSeg_MacroAvg"] = {k: round(float(np.mean([sp[k] for sp in hq_res.values()])), 2) for k in keys}
        results["hqseg"] = hq_res
    if coco_con := eval_coco_concept(pred_api, data_dir, max_imgs=n_con):
        results["coco_concept"] = coco_con
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
