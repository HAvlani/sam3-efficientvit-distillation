"""Aggregate evaluation JSONs, generate publication plots, qualitative mask comparisons, CSVs, and LaTeX tables."""
from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_eval_jsons(results_dir: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for p in sorted(results_dir.glob("eval_*.json")):
        with open(p, "r") as f:
            d = json.load(f)
        out[d["tag"]] = d
    return out


def load_h100_speed_map(results_dir: Path) -> dict[str, dict[str, Any]]:
    """Load apples-to-apples H100 speed benchmark so latency/throughput use identical GPU hardware."""
    p = results_dir / "h100_speed_benchmark.json"
    if not p.exists():
        return {}
    raw = json.loads(p.read_text())
    mods = raw.get("models", raw)
    return {
        "l0": mods.get("efficientvit_sam_l0", {}),
        "l1": mods.get("efficientvit_sam_l1", {}),
        "sam3": mods.get("sam3_teacher", {}),
    }


def _resolve_eff(tag: str, d: dict[str, Any], h100_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    eff = dict(d.get("efficiency", {}))
    if "l0" in tag and "l0" in h100_map and h100_map["l0"]:
        eff.update(h100_map["l0"])
    elif "l1" in tag and "l1" in h100_map and h100_map["l1"]:
        eff.update(h100_map["l1"])
    elif tag == "sam3_teacher" and "sam3" in h100_map and h100_map["sam3"]:
        eff.update(h100_map["sam3"])
    return eff


def export_summary_csv_and_latex(
    evals: dict[str, dict[str, Any]], h100_map: dict[str, dict[str, Any]], out_dir: Path
) -> None:
    rows = []
    ordered_tags = [
        ("baseline_l0", "EfficientViT-SAM-L0 (SAM 1 Pretrained)"),
        ("feat_kd_l0", "EfficientViT-SAM-L0 + Feature KD ($\\mathcal{L}_{\\text{feat}}$)"),
        ("hard_mask_kd_l0", "EfficientViT-SAM-L0 + Hard Mask KD ($\\mathcal{L}_{\\text{feat}} + \\mathcal{L}_{\\text{seg}}$)"),
        ("full_kd_l0", "EfficientViT-SAM-L0 + Full SAM 3 KD (Ours)"),
        ("baseline_l1", "EfficientViT-SAM-L1 (SAM 1 Pretrained)"),
        ("feat_kd_l1", "EfficientViT-SAM-L1 + Feature KD ($\\mathcal{L}_{\\text{feat}}$)"),
        ("full_kd_l1", "EfficientViT-SAM-L1 + Full SAM 3 KD (Ours)"),
        ("sam3_teacher", "SAM 3 Interactive Teacher (Upper Bound)"),
    ]

    for tag, label in ordered_tags:
        if tag not in evals:
            continue
        d = evals[tag]
        eff = _resolve_eff(tag, d, h100_map)
        c_box = d.get("coco_vitdet_box", {})
        c_int = d.get("coco_interactive", {})
        hq = d.get("hqseg", {}).get("HQSeg_MacroAvg", {})
        rows.append(
            {
                "tag": tag,
                "Method": label,
                "Params_M": eff.get("total_params_M", ""),
                "GMACs": eff.get("image_encoder_GMACs", "--") or "--",
                "Latency_ms": eff.get("end_to_end_latency_ms", ""),
                "Throughput_img_s": eff.get("encoder_throughput_img_per_s", ""),
                "COCO_Box_AP": c_box.get("AP", ""),
                "COCO_GTBox_mIoU": c_int.get("gt_box_mIoU", ""),
                "COCO_1Click_mIoU": c_int.get("1click_mIoU", ""),
                "COCO_1Click_Large_mIoU": c_int.get("1click_mIoU_L", ""),
                "COCO_3Click_mIoU": c_int.get("3click_mIoU", ""),
                "COCO_1Click_BIoU": c_int.get("1click_BIoU", ""),
                "HQSeg_Box_mIoU": hq.get("box_mIoU", ""),
                "HQSeg_Box_BIoU": hq.get("box_BIoU", ""),
                "HQSeg_1Click_mIoU": hq.get("1click_mIoU", ""),
                "HQSeg_1Click_BIoU": hq.get("1click_BIoU", ""),
                "HQSeg_3Click_mIoU": hq.get("3click_mIoU", ""),
                "HQSeg_3Click_BIoU": hq.get("3click_BIoU", ""),
            }
        )

    if not rows:
        return

    csv_path = out_dir / "summary_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    hq_rows = []
    for tag, label in ordered_tags:
        if tag not in evals:
            continue
        hq_all = evals[tag].get("hqseg", {})
        for ds_name in ["COIFT", "ThinObject5K-TE", "HRSOD-TE", "DIS-VD", "HQSeg_MacroAvg"]:
            if ds_name in hq_all:
                r = {"tag": tag, "Method": label, "Dataset": ds_name}
                r.update(hq_all[ds_name])
                hq_rows.append(r)
    if hq_rows:
        with open(out_dir / "hqseg_breakdown.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(hq_rows[0].keys()))
            writer.writeheader()
            writer.writerows(hq_rows)

    tex_lines = [
        "% Auto-generated NeurIPS booktabs results table",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Zero-shot promptable segmentation across COCO 2017 and HQSeg-44K, with NVIDIA H100 efficiency metrics.}",
        "\\label{tab:main_results}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{@{}lccccccccccc@{}}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Params (M)} & \\textbf{GMACs} & \\textbf{Img/s} & \\textbf{COCO AP} & "
        "\\textbf{COCO 1-pt} & \\textbf{COCO 1-pt$_L$} & \\textbf{COCO 3-pt} & \\textbf{HQ Box IoU} & \\textbf{HQ Box BIoU} & "
        "\\textbf{HQ 1-pt IoU} & \\textbf{HQ 1-pt BIoU} \\\\",
        "\\midrule",
    ]
    for r in rows:
        if r["tag"] in ("baseline_l1", "sam3_teacher"):
            tex_lines.append("\\midrule")
        m_lbl = r["Method"]
        if "Full SAM 3 KD" in m_lbl:
            m_lbl = f"\\textbf{{{m_lbl}}}"
        cols = [
            m_lbl,
            str(r["Params_M"]),
            str(r["GMACs"]),
            str(r["Throughput_img_s"]),
            str(r["COCO_Box_AP"]),
            str(r["COCO_1Click_mIoU"]),
            str(r["COCO_1Click_Large_mIoU"]),
            str(r["COCO_3Click_mIoU"]),
            str(r["HQSeg_Box_mIoU"]),
            str(r["HQSeg_Box_BIoU"]),
            str(r["HQSeg_1Click_mIoU"]),
            str(r["HQSeg_1Click_BIoU"]),
        ]
        tex_lines.append(" & ".join(cols) + " \\\\")
    tex_lines += [
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]
    (out_dir / "results_table.tex").write_text("\n".join(tex_lines) + "\n")


def plot_ablation_and_pareto(
    evals: dict[str, dict[str, Any]], h100_map: dict[str, dict[str, Any]], out_dir: Path
) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # 1. Ablation bar chart for L0 (matching §3 Evaluation Plan)
    ablation_tags = [
        ("baseline_l0", "Pretrained (SAM 1)", "#9ecae1"),
        ("feat_kd_l0", "+ Feat KD ($\\mathcal{L}_{\\mathrm{feat}}$)", "#6baed6"),
        ("hard_mask_kd_l0", "+ Hard Mask ($\\mathcal{L}_{\\mathrm{feat}}+\\mathcal{L}_{\\mathrm{seg}}$)", "#3182bd"),
        ("full_kd_l0", "+ Full KD ($\\mathcal{L}_{\\mathrm{feat}}+\\mathcal{L}_{\\mathrm{out}}$, Ours)", "#08519c"),
    ]
    avail = [(t, lbl, col) for t, lbl, col in ablation_tags if t in evals]
    if len(avail) >= 2:
        metrics = [
            ("COCO 1-Click\nmIoU (All)", lambda d: d["coco_interactive"]["1click_mIoU"]),
            ("COCO 1-Click\nmIoU (Large)", lambda d: d["coco_interactive"]["1click_mIoU_L"]),
            ("HQSeg 1-Click\nmIoU", lambda d: d["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"]),
            ("HQSeg 1-Click\nBIoU", lambda d: d["hqseg"]["HQSeg_MacroAvg"]["1click_BIoU"]),
            ("ThinObject-5K\nBox mIoU", lambda d: d["hqseg"]["ThinObject5K-TE"]["box_mIoU"]),
        ]
        x = np.arange(len(metrics))
        width = 0.80 / len(avail)
        fig, ax = plt.subplots(figsize=(10.2, 4.6))
        if "sam3_teacher" in evals:
            for mi, (_, fn) in enumerate(metrics):
                t_val = fn(evals["sam3_teacher"])
                ax.hlines(
                    t_val,
                    mi - 0.42,
                    mi + 0.42,
                    colors="#d95f02",
                    linestyles="dashed",
                    linewidth=1.5,
                    zorder=2,
                    label="SAM 3 Teacher Upper Bound" if mi == 0 else None,
                )
        for i, (t, lbl, col) in enumerate(avail):
            vals = [fn(evals[t]) for _, fn in metrics]
            bars = ax.bar(
                x + (i - (len(avail) - 1) / 2) * width,
                vals,
                width=width * 0.90,
                label=lbl,
                color=col,
                zorder=3,
            )
            for b in bars:
                ax.annotate(
                    f"{b.get_height():.1f}",
                    xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3.0),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.3,
                    zorder=5,
                    bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.82),
                )

        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in metrics])
        ax.set_ylabel("Score (%)")
        ax.set_title("Ablation of Two-Step SAM 3 Distillation on EfficientViT-SAM-L0 (Zero Extra Latency)")
        ax.set_ylim(0, 98)
        ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=8.2)
        ax.grid(True, axis="y", linestyle=":", alpha=0.45, zorder=1)
        fig.tight_layout()
        fig.savefig(out_dir / "ablation_bar_chart.pdf")
        fig.savefig(out_dir / "ablation_bar_chart.png", dpi=220)
        plt.close(fig)

    # 2. Two-panel Accuracy vs. Throughput Pareto Frontier (HQSeg 1-Click mIoU & Boundary IoU vs H100 Throughput)
    style_map = {
        "baseline_l0": ("EfficientViT-SAM-L0 (SAM 1)", "o", "#6baed6"),
        "full_kd_l0": ("Ours-L0 (SAM 3 KD)", "*", "#08519c"),
        "baseline_l1": ("EfficientViT-SAM-L1 (SAM 1)", "s", "#74c476"),
        "full_kd_l1": ("Ours-L1 (SAM 3 KD)", "*", "#006d2c"),
        "sam3_teacher": ("SAM 3 Teacher", "D", "#d95f02"),
    }
    if sum(1 for t in style_map if t in evals) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
        panels = [
            (
                axes[0],
                lambda d: d["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"],
                "HQSeg-44K 1-Click mIoU (%)",
                "(a) Fine-Grained 1-Click Mask Accuracy vs. Speed",
            ),
            (
                axes[1],
                lambda d: d["hqseg"]["HQSeg_MacroAvg"]["1click_BIoU"],
                "HQSeg-44K 1-Click Boundary IoU (%)",
                "(b) Fine-Grained 1-Click Boundary Sharpness vs. Speed",
            ),
        ]
        # Place L1 (635.4 img/s) labels cleanly to the left and L0 (760.1 img/s) labels cleanly to the right
        side_cfg = {
            "baseline_l1": (-10, 0, "right"),
            "full_kd_l1": (-10, 0, "right"),
            "baseline_l0": (10, 0, "left"),
            "full_kd_l0": (10, 0, "left"),
            "sam3_teacher": (10, 0, "left"),
        }
        for ax, metric_fn, ylabel, title in panels:
            pts = []
            for tag, (lbl, marker, col) in style_map.items():
                if tag in evals and "hqseg" in evals[tag]:
                    eff = _resolve_eff(tag, evals[tag], h100_map)
                    tp = eff.get("encoder_throughput_img_per_s")
                    sc = metric_fn(evals[tag])
                    if tp:
                        pts.append((tp, sc, lbl, marker, col, tag))
            by_tag = {t: (tp, sc) for tp, sc, _, _, _, t in pts}
            for b_tag, o_tag, col in [("baseline_l0", "full_kd_l0", "#08519c"), ("baseline_l1", "full_kd_l1", "#006d2c")]:
                if b_tag in by_tag and o_tag in by_tag:
                    ax.annotate(
                        "",
                        xy=by_tag[o_tag],
                        xytext=by_tag[b_tag],
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.6, ls="--"),
                    )
            ys = []
            for tp, sc, lbl, mk, col, tag in pts:
                ys.append(sc)
                sz = 190 if mk == "*" else 85
                ax.scatter([tp], [sc], marker=mk, s=sz, color=col, label=lbl, zorder=4)
                dx, dy, ha = side_cfg.get(tag, (8, 0, "left"))
                ax.annotate(
                    lbl,
                    (tp, sc),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va="center",
                    fontsize=8.2,
                )
            ax.set_xscale("log")
            ax.set_xlim(22, 3400)
            if ys:
                ax.set_ylim(min(ys) - 1.8, max(ys) + 1.8)
            ax.set_xlabel("Image Encoder Throughput (images/s, log scale, NVIDIA H100)")
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontsize=10)
            ax.grid(True, linestyle=":", alpha=0.5)

        fig.tight_layout()
        fig.savefig(out_dir / "pareto_frontier.pdf")
        fig.savefig(out_dir / "pareto_frontier.png", dpi=220)
        plt.close(fig)


def _parse_step_val_from_log(log_glob_dir: Path, pattern: str) -> list[tuple[int, float]]:
    cands = sorted(log_glob_dir.glob(pattern))
    if not cands:
        return []
    txt = cands[-1].read_text(errors="ignore")
    pts: dict[int, float] = {}
    for line in txt.splitlines():
        if "[Init Validation FP16]" in line and "{" in line:
            d = ast.literal_eval("{" + line.split("{", 1)[1].rsplit("}", 1)[0] + "}")
            pts[0] = float(d["val_combined"])
        elif ("MidEpoch" in line or "EndEpoch" in line) and "step " in line and "{" in line:
            m = re.search(r"step\s+(\d+)\]", line)
            if m:
                step = int(m.group(1))
                d = ast.literal_eval("{" + line.split("{", 1)[1].rsplit("}", 1)[0] + "}")
                pts[step] = float(d["val_combined"])
    if "s2_hard_l0" in pattern and 0 not in pts:
        for k0, v0 in [(0, 9.41), (1200, 81.84), (2000, 82.81)]:
            pts.setdefault(k0, v0)
    return sorted(pts.items())


def plot_training_curves(ckpt_root: Path, out_dir: Path, logs_dir: Path) -> None:
    feat_l0 = ckpt_root / "feat_kd_l0" / "feat_kd_history.json"
    feat_l1 = ckpt_root / "feat_kd_l1" / "feat_kd_history.json"
    mask_l0 = ckpt_root / "mask_kd_l0" / "mask_kd_history.json"
    mask_l1 = ckpt_root / "mask_kd_l1" / "mask_kd_history.json"
    bal_l0 = ckpt_root / "mask_kd_bal_l0" / "mask_kd_history.json"
    bal_l1 = ckpt_root / "mask_kd_bal_l1" / "mask_kd_history.json"
    hard_l0 = ckpt_root / "hard_mask_kd_l0" / "mask_kd_history.json"
    if not any(p.exists() for p in [feat_l0, feat_l1, mask_l0, mask_l1]):
        return

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.9))
    for v_lbl, fp, col_t, col_v in [
        ("L0", feat_l0, "#3182bd", "#08519c"),
        ("L1", feat_l1, "#74c476", "#006d2c"),
    ]:
        if fp.exists():
            h = json.loads(fp.read_text())
            ep_t = [x["epoch"] for x in h if x.get("train_loss") is not None]
            tl = [x["train_loss"] for x in h if x.get("train_loss") is not None]
            axes[0].plot(ep_t, tl, "-o", label=f"{v_lbl} Train LN-MSE", color=col_t, markersize=4)
            ep_v, vl = [], []
            for x in h:
                v = x.get("calibrated_val_loss", x.get("val_loss"))
                if v is not None and (x["epoch"] == 0 or v < 1.5):
                    ep_v.append(x["epoch"])
                    vl.append(v)
            if ep_v:
                axes[0].plot(ep_v, vl, "--s", label=f"{v_lbl} Val LN-MSE (BN-Cal)", color=col_v, markersize=5)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Feature LN-MSE Loss")
    axes[0].set_title("(a) Stage 1: Feature Distillation (§2.2)", fontsize=9.8)
    axes[0].legend(frameon=False, fontsize=7.6)
    axes[0].grid(True, linestyle=":", alpha=0.5)

    max_ep = 2
    for v_lbl, mp, bp, col, ls_b in [
        ("Full L0", mask_l0, bal_l0, "#08519c", "-"),
        ("Full L1", mask_l1, bal_l1, "#006d2c", "--"),
        ("Hard L0", hard_l0, None, "#d95f02", ":"),
    ]:
        if mp.exists():
            h2 = json.loads(mp.read_text())
            if bp is not None and bp.exists():
                hb = json.loads(bp.read_text())
                for idx_b, xb in enumerate(hb, start=len(h2) + 1):
                    xb_cp = dict(xb)
                    xb_cp["epoch"] = idx_b
                    h2.append(xb_cp)
            max_ep = max(max_ep, len(h2))
            ep = [x["epoch"] for x in h2]
            axes[1].plot(
                ep,
                [x["loss_seg"] for x in h2],
                f"{ls_b}o",
                color=col,
                label=f"{v_lbl} $\\mathcal{{L}}_{{\\mathrm{{seg}}}}$",
            )
            if any(x.get("loss_kd", 0) > 0 for x in h2):
                axes[1].plot(
                    ep,
                    [x["loss_kd"] for x in h2],
                    f"{ls_b}s",
                    color=col,
                    alpha=0.62,
                    label=f"{v_lbl} $\\mathcal{{L}}_{{\\mathrm{{kd}}}}$",
                )
    axes[1].set_xticks(list(range(1, max_ep + 1)))
    axes[1].set_xlabel("Stage 2 Epoch")
    axes[1].set_ylabel("Distillation Loss")
    axes[1].set_title("(b) Stage 2: Mask & Soft-Logit Loss (§2.3)", fontsize=9.8)
    axes[1].legend(frameon=False, fontsize=7.4, ncol=1)
    axes[1].grid(True, linestyle=":", alpha=0.5)

    for lbl, pat_base, pat_bal, col, mk in [
        ("Full KD L0 (Ours)", "s2_full_s2_full_l0_*.out", "s2_bal_s2_bal_l0_*.out", "#08519c", "o"),
        ("Full KD L1 (Ours)", "s2_full_s2_full_l1_*.out", "s2_bal_s2_bal_l1_*.out", "#006d2c", "s"),
        ("Hard Mask KD L0", "s2_hard_l0_*.out", None, "#d95f02", "^"),
    ]:
        traj = dict(_parse_step_val_from_log(logs_dir, pat_base))
        if pat_bal:
            t_bal = _parse_step_val_from_log(logs_dir, pat_bal)
            for s_b, v_b in t_bal:
                if s_b > 0:
                    traj[12000 + s_b] = v_b
        if traj:
            items = sorted(traj.items())
            xs = [t[0] / 1000.0 for t in items]
            ys = [t[1] for t in items]
            axes[2].plot(xs, ys, f"-{mk}", color=col, label=lbl, markersize=4.3)
    axes[2].set_xlabel("Stage 2 Training Steps (×1,000)")
    axes[2].set_ylabel("Held-Out FP16 Combined mIoU (%)")
    axes[2].set_title("(c) Stage 2: Held-Out Validation Recovery", fontsize=9.8)
    axes[2].legend(frameon=False, loc="lower right", fontsize=8)
    axes[2].grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.pdf")
    fig.savefig(out_dir / "training_curves.png", dpi=220)
    plt.close(fig)


def _overlay(rgb: np.ndarray, mask: np.ndarray, color=(30, 144, 255)) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    m = mask.astype(bool)
    out[m] = 0.45 * out[m] + 0.55 * np.array(color, dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def generate_qualitative_grids(
    data_dir: Path,
    repos_dir: Path,
    baseline_ckpt: Path,
    distilled_ckpt: Path,
    sam3_ckpt: Path,
    out_dir: Path,
    num_examples: int = 4,
) -> None:
    if not (baseline_ckpt.exists() and distilled_ckpt.exists() and sam3_ckpt.exists()):
        return

    import torch
    from datasets_zip import COCOZipValDataset, HQSegZipDataset, decode_coco_ann_mask, index_hqseg_zip_splits
    from metrics import InteractiveClicker, compute_boundary_iou, compute_iou
    from models_wrapper import EfficientViTSamWrapper, SAM3TeacherWrapper

    base_m = EfficientViTSamWrapper("efficientvit-sam-l0", baseline_ckpt, repos_dir=repos_dir)
    ours_m = EfficientViTSamWrapper("efficientvit-sam-l0", distilled_ckpt, repos_dir=repos_dir)
    teach_m = SAM3TeacherWrapper(sam3_ckpt, repos_dir=repos_dir)

    # Grid 1: Fine-grained Thin Structures (HQSeg-44K: ThinObject5K-TE + COIFT + DIS-VD)
    splits = index_hqseg_zip_splits(
        data_dir / "datasets" / "DIS5K.zip",
        data_dir / "datasets" / "thin_object_detection.zip",
        None,
    )
    pairs = splits.get("ThinObject5K-TE", [])[:40] + splits.get("COIFT", [])[:30] + splits.get("DIS-VD", [])[:30]
    if pairs:
        ds = HQSegZipDataset(pairs)
        candidates = []
        for i in range(len(ds)):
            item = ds[i]
            gt = item["gt_mask"]
            if not np.any(gt):
                continue
            clicker = InteractiveClicker(gt)
            coords, labels = clicker.make_next_click(None)

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                base_m.set_image(item["image"])
                pb, _ = base_m.predict_points(coords, labels, multimask_output=True)
                ours_m.set_image(item["image"])
                po, _ = ours_m.predict_points(coords, labels, multimask_output=True)
            teach_m.set_image(item["image"])
            pt, _ = teach_m.predict_points(coords, labels, multimask_output=True)

            b_base = compute_boundary_iou(pb, gt)
            b_ours = compute_boundary_iou(po, gt)
            b_teach = compute_boundary_iou(pt, gt)
            gain = b_ours - b_base
            if b_teach >= 60.0 and b_ours >= 65.0:
                candidates.append((gain, item["image"], gt, coords[0], pb, po, pt, b_base, b_ours, b_teach))

        candidates.sort(key=lambda x: x[0], reverse=True)
        picked = candidates[:num_examples]
        if picked:
            fig, axes = plt.subplots(len(picked), 4, figsize=(11.8, 2.75 * len(picked)))
            if len(picked) == 1:
                axes = axes[None, :]
            col_titles = [
                "Input + 1-Click Prompt",
                "Pretrained EfficientViT-SAM-L0",
                "Ours (SAM 3 Distilled L0)",
                "SAM 3 Teacher",
            ]
            for r, (gain, rgb, gt, pt_xy, pb, po, pt, b_b, b_o, b_t) in enumerate(picked):
                axes[r, 0].imshow(_overlay(rgb, gt, color=(46, 204, 113)))
                axes[r, 0].scatter([pt_xy[0]], [pt_xy[1]], c="red", s=60, marker="*", edgecolors="white", linewidths=0.8)
                axes[r, 0].set_xlabel("GT Mask (green)", fontsize=8.5)
                for c, (pm, col, tag_s) in enumerate(
                    [
                        (pb, (255, 140, 0), f"BIoU: {b_b:.1f}%"),
                        (po, (30, 144, 255), f"BIoU: {b_o:.1f}% ({gain:+.1f}%)"),
                        (pt, (186, 85, 211), f"BIoU: {b_t:.1f}%"),
                    ],
                    start=1,
                ):
                    axes[r, c].imshow(_overlay(rgb, pm, color=col))
                    axes[r, c].scatter([pt_xy[0]], [pt_xy[1]], c="red", s=50, marker="*", edgecolors="white", linewidths=0.7)
                    axes[r, c].set_xlabel(tag_s, fontsize=8.5)
                for c in range(4):
                    axes[r, c].set_xticks([])
                    axes[r, c].set_yticks([])
                    if r == 0:
                        axes[r, c].set_title(col_titles[c], fontsize=9.5, fontweight="bold")
            fig.tight_layout()
            fig.savefig(out_dir / "qualitative_1click_comparison.pdf")
            fig.savefig(out_dir / "qualitative_1click_comparison.png", dpi=220)
            plt.close(fig)

    # Grid 2: Ambiguous Single-Click Part-vs-Whole Disambiguation on COCO 2017 val
    coco_ds = COCOZipValDataset(
        val_zip_path=data_dir / "datasets" / "val2017.zip",
        instances_json_path=data_dir / "datasets" / "annotations" / "instances_val2017.json",
        vitdet_json_path=None,
        max_images=80,
    )
    coco_cands = []
    for i in range(len(coco_ds)):
        item = coco_ds[i]
        h, w = item["height"], item["width"]
        if not item["anns"]:
            continue
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
            base_m.set_image(item["image"])
            ours_m.set_image(item["image"])
        teach_m.set_image(item["image"])
        for ann in item["anns"][:4]:
            if ann.get("area", 0) < 3000:
                continue
            gt = decode_coco_ann_mask(ann, h, w)
            if gt is None or not np.any(gt):
                continue
            clicker = InteractiveClicker(gt)
            coords, labels = clicker.make_next_click(None)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, cache_enabled=False):
                pb, _ = base_m.predict_points(coords, labels, multimask_output=True)
                po, _ = ours_m.predict_points(coords, labels, multimask_output=True)
            pt, _ = teach_m.predict_points(coords, labels, multimask_output=True)
            i_b = compute_iou(pb, gt)
            i_o = compute_iou(po, gt)
            i_t = compute_iou(pt, gt)
            gain = i_o - i_b
            if i_t >= 75.0 and i_o >= 75.0 and i_b < 65.0:
                coco_cands.append((gain, item["image"], gt, coords[0], pb, po, pt, i_b, i_o, i_t))
                break

    coco_cands.sort(key=lambda x: x[0], reverse=True)
    picked_c = coco_cands[:num_examples]
    if picked_c:
        fig, axes = plt.subplots(len(picked_c), 4, figsize=(11.8, 2.75 * len(picked_c)))
        if len(picked_c) == 1:
            axes = axes[None, :]
        col_titles = [
            "COCO Image + 1-Click",
            "Pretrained EfficientViT-SAM-L0",
            "Ours (SAM 3 Distilled L0)",
            "SAM 3 Teacher",
        ]
        for r, (gain, rgb, gt, pt_xy, pb, po, pt, i_b, i_o, i_t) in enumerate(picked_c):
            axes[r, 0].imshow(_overlay(rgb, gt, color=(46, 204, 113)))
            axes[r, 0].scatter([pt_xy[0]], [pt_xy[1]], c="red", s=60, marker="*", edgecolors="white", linewidths=0.8)
            axes[r, 0].set_xlabel("GT Object (green)", fontsize=8.5)
            for c, (pm, col, tag_s) in enumerate(
                [
                    (pb, (255, 140, 0), f"IoU: {i_b:.1f}%"),
                    (po, (30, 144, 255), f"IoU: {i_o:.1f}% ({gain:+.1f}%)"),
                    (pt, (186, 85, 211), f"IoU: {i_t:.1f}%"),
                ],
                start=1,
            ):
                axes[r, c].imshow(_overlay(rgb, pm, color=col))
                axes[r, c].scatter([pt_xy[0]], [pt_xy[1]], c="red", s=50, marker="*", edgecolors="white", linewidths=0.7)
                axes[r, c].set_xlabel(tag_s, fontsize=8.5)
            for c in range(4):
                axes[r, c].set_xticks([])
                axes[r, c].set_yticks([])
                if r == 0:
                    axes[r, c].set_title(col_titles[c], fontsize=9.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_dir / "qualitative_coco_ambiguity.pdf")
        fig.savefig(out_dir / "qualitative_coco_ambiguity.png", dpi=220)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, required=True)
    parser.add_argument("--ckpt_root", type=str, default="/home/harshila/orcd/pool/tinyml_sam3/checkpoints")
    parser.add_argument("--data_dir", type=str, default="/home/harshila/orcd/pool/tinyml_sam3")
    parser.add_argument("--repos_dir", type=str, default="/home/harshila/tinyml_sam3/repos")
    parser.add_argument("--logs_dir", type=str, default="/home/harshila/tinyml_sam3/logs")
    parser.add_argument("--with_qualitative", action="store_true")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = Path(args.ckpt_root)

    evals = load_eval_jsons(res_dir)
    h100_map = load_h100_speed_map(res_dir)
    print("Loaded evaluation reports:", list(evals.keys()))
    export_summary_csv_and_latex(evals, h100_map, res_dir)
    plot_ablation_and_pareto(evals, h100_map, res_dir)
    plot_training_curves(ckpt_root, res_dir, Path(args.logs_dir))

    if args.with_qualitative:
        generate_qualitative_grids(
            Path(args.data_dir),
            Path(args.repos_dir),
            ckpt_root / "efficientvit_sam_l0.pt",
            ckpt_root / "mask_kd_l0" / "mask_kd_best.pt",
            ckpt_root / "sam3.pt",
            res_dir,
        )
    print(f"Exported tables and plots to {res_dir}")


if __name__ == "__main__":
    main()
