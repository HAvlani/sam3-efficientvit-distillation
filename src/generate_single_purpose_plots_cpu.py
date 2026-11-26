"""Generate single-purpose, single-panel, high-readability academic charts locally (CPU).
Every figure has ONE clear chart with large 10.5-12pt STIX serif fonts for effortless slide reading."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 1.05,
    "axes.edgecolor": "#1A1A1A",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.95,
    "ytick.major.width": 0.95,
    "xtick.major.size": 4.2,
    "ytick.major.size": 4.2,
    "font.size": 12.0,
})

C_SAM1 = "#6E7B8B"
C_SAM3 = "#B84A27"
C_OURS_L0 = "#1B4F9C"
C_OURS_L1 = "#0E7490"
C_TINY_B0 = "#6B3FA0"
C_FAIL = "#B91C1C"
C_LIGHT_BLUE = "#6E96C8"


def style_ax(ax: plt.Axes, ygrid: bool = True, xgrid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if ygrid:
        ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color="#DCE2EA", zorder=0)
    if xgrid:
        ax.xaxis.grid(True, linestyle="--", linewidth=0.7, color="#DCE2EA", zorder=0)
    ax.set_axisbelow(True)


def load_json(p: Path) -> dict | list:
    with open(p, "r") as f:
        return json.load(f)


def main() -> None:
    res_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir = res_dir / "academic_figs"
    out_dir.mkdir(parents=True, exist_ok=True)

    e_sam3 = load_json(res_dir / "eval_sam3_teacher.json")
    e_b_l0 = load_json(res_dir / "eval_baseline_l0.json")
    e_b_l1 = load_json(res_dir / "eval_baseline_l1.json")
    e_f_l0 = load_json(res_dir / "eval_feat_kd_l0.json")
    e_f_l1 = load_json(res_dir / "eval_feat_kd_l1.json")
    e_p_l0 = load_json(res_dir / "eval_l0_pure_kd.json")
    e_p_u1 = load_json(res_dir / "eval_unified768_pure_kd.json")
    e_h_l0 = load_json(res_dir / "eval_hard_mask_kd_l0.json")
    e_u_l0 = load_json(res_dir / "eval_full_kd_l0.json")
    e_o_l0 = load_json(res_dir / "eval_dereg_kd_l0.json")
    e_ptq8 = load_json(res_dir / "eval_quant_int8_l0.json")
    e_ptq4 = load_json(res_dir / "eval_quant_w4a8_l0.json")
    e_qat8 = load_json(res_dir / "eval_qat_int8_l0.json")
    e_qat4 = load_json(res_dir / "eval_qat_w4_l0.json")
    e_b0_4 = load_json(res_dir / "eval_qat_w4_b0.json")
    speed = load_json(res_dir / "h100_tinyml_speed_benchmark.json")["models"]

    # 1. Step 1 Training Convergence (Single Chart)
    h_l0 = load_json(res_dir / "histories" / "feat_kd_l0_history.json")
    h_l1 = load_json(res_dir / "histories" / "feat_kd_l1_history.json")
    h_b0 = load_json(res_dir / "histories" / "feat_kd_b0_history.json")

    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ep_l0 = [d["epoch"] for d in h_l0]
    vl_l0 = [d.get("calibrated_val_loss", d["val_loss"]) for d in h_l0]
    tr_l0 = [d["train_loss"] for d in h_l0 if d["train_loss"] is not None]
    ep_l1 = [d["epoch"] for d in h_l1]
    vl_l1 = [d.get("calibrated_val_loss", d["val_loss"]) for d in h_l1]
    ep_b0 = [d["epoch"] for d in h_b0]
    vl_b0 = [d.get("calibrated_val_loss", d["val_loss"]) for d in h_b0]

    ax.plot(ep_l0, vl_l0, "-o", color=C_OURS_L0, linewidth=2.2, markersize=5.5, label="L0 Val (30.7M → 0.25)")
    ax.plot(ep_l0[1:], tr_l0, "--", color=C_OURS_L0, linewidth=1.4, alpha=0.65, label="L0 Train")
    ax.plot(ep_l1, vl_l1, "-s", color=C_OURS_L1, linewidth=2.0, markersize=5.2, label="L1 Val (43.6M → 0.23)")
    ax.plot(ep_b0, vl_b0, "-^", color=C_TINY_B0, linewidth=2.0, markersize=5.5, label="B0 Val (1.1M → 0.48)")
    ax.annotate(
        "−87% LN-MSE\n(Epoch 12: 0.25)",
        xy=(12, vl_l0[-1]),
        xytext=(7.3, 0.92),
        fontsize=10.5,
        fontweight="bold",
        color=C_OURS_L0,
        arrowprops=dict(arrowstyle="->", color=C_OURS_L0, lw=1.2),
    )
    ax.set_xlabel("Epoch (50K Cached SAM 3 Embeddings)", fontsize=11.5)
    ax.set_ylabel("LayerNormed MSE ($\\mathcal{L}_{\\mathrm{feat}}$)", fontsize=11.5)
    ax.set_xlim(-0.3, 12.5)
    ax.set_ylim(0.1, 2.55)
    style_ax(ax)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.8)
    fig.tight_layout(pad=0.5)
    fig.savefig(out_dir / "fig_s_training.pdf")
    fig.savefig(out_dir / "fig_s_training.png", dpi=240)
    plt.close(fig)

    # 2. COCO 1-Click by Object Scale (Unified L1 Pure SAM 3 KD vs SAM 1 L1 & SAM 3)
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    scales = ["Small ($<32^2$)", "Medium ($32^2$–$96^2$)", "Large ($>96^2$)", "Overall (7,117 inst.)"]
    x1 = np.arange(len(scales))
    w = 0.24
    v_sam1 = [e_b_l1["coco_interactive"]["1click_mIoU_S"], e_b_l1["coco_interactive"]["1click_mIoU_M"], e_b_l1["coco_interactive"]["1click_mIoU_L"], e_b_l1["coco_interactive"]["1click_mIoU"]]
    v_ours = [e_p_u1["coco_interactive"]["1click_mIoU_S"], e_p_u1["coco_interactive"]["1click_mIoU_M"], e_p_u1["coco_interactive"]["1click_mIoU_L"], e_p_u1["coco_interactive"]["1click_mIoU"]]
    v_sam3 = [e_sam3["coco_interactive"]["1click_mIoU_S"], e_sam3["coco_interactive"]["1click_mIoU_M"], e_sam3["coco_interactive"]["1click_mIoU_L"], e_sam3["coco_interactive"]["1click_mIoU"]]

    b1 = ax.bar(x1 - w, v_sam1, w, label="EfficientViT-SAM-L1 (SAM 1)", color=C_SAM1, edgecolor="#1A1A1A", linewidth=0.7)
    b2 = ax.bar(x1, v_ours, w, label="Ours (144M Unified, Pure KD)", color=C_OURS_L0, edgecolor="#1A1A1A", linewidth=0.7)
    b3 = ax.bar(x1 + w, v_sam3, w, label="SAM 3 Teacher (860M)", color=C_SAM3, edgecolor="#1A1A1A", linewidth=0.7, alpha=0.88)

    for bars, fw in ((b1, "normal"), (b2, "bold"), (b3, "normal")):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 1.0, f"{hv + 1e-6:.1f}", ha="center", va="bottom", fontsize=10.2, fontweight=fw)

    ax.annotate(
        "+6.1 M / +4.5 L vs. SAM 1\n(13.1× faster than SAM 3)",
        xy=(1.5, 70.5),
        xytext=(1.6, 81.5),
        fontsize=10.2,
        fontweight="bold",
        color=C_OURS_L0,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_OURS_L0, lw=1.2),
    )
    ax.set_xticks(x1)
    ax.set_xticklabels(scales, fontsize=11.2)
    ax.set_ylabel("COCO 1-Click mIoU (%)", fontsize=11.8)
    ax.set_ylim(30, 95)
    style_ax(ax)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10.0, ncol=3)
    fig.tight_layout(pad=0.5)
    fig.savefig(out_dir / "fig_s_coco_scales.pdf")
    fig.savefig(out_dir / "fig_s_coco_scales.png", dpi=240)
    plt.close(fig)

    # 3. HQSeg-44K Sub-Datasets (Unified L1 Pure SAM 3 KD vs SAM 1 L1 & SAM 3)
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    ds_names = ["COIFT (280)", "ThinObject-5K (500)", "DIS-VD (470)", "Macro-Avg (1,250)"]
    x2 = np.arange(len(ds_names))
    h_sam1 = [e_b_l1["hqseg"]["COIFT"]["1click_mIoU"], e_b_l1["hqseg"]["ThinObject5K-TE"]["1click_mIoU"], e_b_l1["hqseg"]["DIS-VD"]["1click_mIoU"], e_b_l1["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"]]
    h_ours = [e_p_u1["hqseg"]["COIFT"]["1click_mIoU"], e_p_u1["hqseg"]["ThinObject5K-TE"]["1click_mIoU"], e_p_u1["hqseg"]["DIS-VD"]["1click_mIoU"], e_p_u1["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"]]
    h_sam3 = [e_sam3["hqseg"]["COIFT"]["1click_mIoU"], e_sam3["hqseg"]["ThinObject5K-TE"]["1click_mIoU"], e_sam3["hqseg"]["DIS-VD"]["1click_mIoU"], e_sam3["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"]]

    hb1 = ax.bar(x2 - w, h_sam1, w, label="EfficientViT-SAM-L1 (SAM 1)", color=C_SAM1, edgecolor="#1A1A1A", linewidth=0.7)
    hb2 = ax.bar(x2, h_ours, w, label="Ours (144M Unified, Pure KD)", color=C_OURS_L0, edgecolor="#1A1A1A", linewidth=0.7)
    hb3 = ax.bar(x2 + w, h_sam3, w, label="SAM 3 Teacher (860M)", color=C_SAM3, edgecolor="#1A1A1A", linewidth=0.7, alpha=0.88)

    for bars, fw in ((hb1, "normal"), (hb2, "bold"), (hb3, "normal")):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 1.2, f"{hv + 1e-6:.1f}", ha="center", va="bottom", fontsize=10.2, fontweight=fw)

    ax.annotate(
        "Pure KD faithfully tracks\nSAM 3 ambiguity (57.5 vs. 56.4)",
        xy=(2.0, h_ours[2] + 5.2),
        xytext=(2.15, 50.0),
        fontsize=10.0,
        fontweight="bold",
        color=C_OURS_L0,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_OURS_L0, lw=1.2),
    )
    ax.set_xticks(x2)
    ax.set_xticklabels(ds_names, fontsize=11.2)
    ax.set_ylabel("HQSeg-44K 1-Click mIoU (%)", fontsize=11.8)
    ax.set_ylim(10, 112)
    style_ax(ax)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.8, ncol=3)
    fig.tight_layout(pad=0.5)
    fig.savefig(out_dir / "fig_s_hqseg_splits.pdf")
    fig.savefig(out_dir / "fig_s_hqseg_splits.png", dpi=240)
    plt.close(fig)

    # 4. Component Ablation (Single Unified L1 Model Progression)
    fig, ax = plt.subplots(figsize=(9.0, 4.35))
    stages = ["SAM 1 Baseline\n(L1, 47.7M)", "Stage 1 Only\n($\\mathcal{L}_{\\mathrm{feat}}$, L1)", "Ours (144M Unified)\n(Stage 1 + Stage 2 KD)", "SAM 3 Teacher\n(860.1M)"]
    evals_abl = [e_b_l1, e_f_l1, e_p_u1, e_sam3]
    xa = np.arange(len(stages))
    wa = 0.24
    m_coco = [e["coco_interactive"]["1click_mIoU"] for e in evals_abl]
    m_hq1 = [e["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"] for e in evals_abl]
    m_hq3 = [e["hqseg"]["HQSeg_MacroAvg"]["3click_mIoU"] for e in evals_abl]

    r1 = ax.bar(xa - wa, m_coco, wa, label="COCO 1-Click mIoU", color=C_LIGHT_BLUE, edgecolor="#1A1A1A", linewidth=0.7)
    r2 = ax.bar(xa, m_hq1, wa, label="HQSeg 1-Click mIoU", color=C_OURS_L0, edgecolor="#1A1A1A", linewidth=0.7)
    r3 = ax.bar(xa + wa, m_hq3, wa, label="HQSeg 3-Click mIoU", color=C_OURS_L1, edgecolor="#1A1A1A", linewidth=0.7)

    for bars in (r1, r2, r3):
        bars[1].set_facecolor(C_FAIL)
        bars[1].set_alpha(0.84)
        bars[-1].set_alpha(0.82)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 1.1, f"{hv + 1e-6:.1f}", ha="center", va="bottom", fontsize=10.2, fontweight="bold" if bar == bars[2] else "normal")

    ax.annotate(
        "Frozen SAM 1 decoder\nmisaligned (9.0% mIoU)",
        xy=(1.0, 21.5),
        xytext=(1.0, 44.0),
        fontsize=10.5,
        color=C_FAIL,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_FAIL, lw=1.2),
    )
    ax.set_xticks(xa)
    ax.set_xticklabels(stages, fontsize=10.8)
    ax.set_ylabel("Segmentation mIoU (%)", fontsize=11.8)
    ax.set_ylim(0, 99)
    style_ax(ax)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10.2, ncol=3)
    fig.tight_layout(pad=0.5)
    fig.savefig(out_dir / "fig_s_ablation.pdf")
    fig.savefig(out_dir / "fig_s_ablation.png", dpi=240)
    fig.savefig(out_dir / "fig_poster_ablation.pdf")
    plt.close(fig)

    # 5. Encoder Feature Quantization Distortion (Single Chart)
    fig, ax = plt.subplots(figsize=(8.4, 4.25))
    err_labels = ["Conv+BN\nFolding Only", "INT8 PTQ\n(Naive)", "INT8 QAT\n(1K Steps)", "4-Bit PTQ\n(Collapsed)", "4-Bit QAT\n(1K Steps)"]
    err_vals = [5.7e-6, 0.089, 0.0038, 1.813, 0.0163]
    err_cols = [C_SAM1, "#DC8686", C_OURS_L1, C_FAIL, C_OURS_L0]
    xe = np.arange(len(err_labels))
    ebars = ax.bar(xe, err_vals, width=0.48, color=err_cols, edgecolor="#1A1A1A", linewidth=0.75)
    ebars[1].set_hatch("//")
    ebars[3].set_hatch("//")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 35.0)
    for bar, v in zip(ebars, err_vals):
        lbl = f"{v:.1e}" if v < 1e-3 else f"{v:.3f}"
        ax.text(bar.get_x() + bar.get_width() / 2, v * 1.7, lbl, ha="center", va="bottom", fontsize=10.5, fontweight="bold")
    ax.annotate(
        "111× lower MSE\nin ~4 minutes",
        xy=(4.0, 0.08),
        xytext=(4.0, 1.65),
        fontsize=10.8,
        fontweight="bold",
        color=C_OURS_L0,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_OURS_L0, lw=1.2),
    )
    ax.set_xticks(xe)
    ax.set_xticklabels(err_labels, fontsize=11.0)
    ax.set_ylabel("Relative Encoder Feature MSE (log scale)", fontsize=11.5)
    style_ax(ax)
    fig.tight_layout(pad=0.5)
    fig.savefig(out_dir / "fig_s_qat_mse.pdf")
    fig.savefig(out_dir / "fig_s_qat_mse.png", dpi=240)
    plt.close(fig)

    # 6. PTQ vs QAT Segmentation Accuracy (Single Chart)
    fig, ax = plt.subplots(figsize=(8.6, 4.25))
    q_groups = ["INT8 Quantization (33.6 MB — 4.0× Smaller)", "4-Bit Quantization (20.9 MB — 6.4× Smaller)"]
    xq = np.arange(len(q_groups))
    wq = 0.17
    ptq_coco = [e_ptq8["coco_interactive"]["1click_mIoU"], e_ptq4["coco_interactive"]["1click_mIoU"]]
    qat_coco = [e_qat8["coco_interactive"]["1click_mIoU"], e_qat4["coco_interactive"]["1click_mIoU"]]
    ptq_hq = [e_ptq8["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"], e_ptq4["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"]]
    qat_hq = [e_qat8["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"], e_qat4["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"]]

    qb1 = ax.bar(xq - 1.5 * wq, ptq_coco, wq, label="Post-Training (COCO)", color="#DC8686", edgecolor="#1A1A1A", linewidth=0.7, hatch="//")
    qb2 = ax.bar(xq - 0.5 * wq, qat_coco, wq, label="4-Min QAT (COCO)", color=C_LIGHT_BLUE, edgecolor="#1A1A1A", linewidth=0.7)
    qb3 = ax.bar(xq + 0.5 * wq, ptq_hq, wq, label="Post-Training (HQSeg)", color=C_FAIL, edgecolor="#1A1A1A", linewidth=0.7, alpha=0.85, hatch="//")
    qb4 = ax.bar(xq + 1.5 * wq, qat_hq, wq, label="4-Min QAT (HQSeg)", color=C_OURS_L0, edgecolor="#1A1A1A", linewidth=0.7)
    ax.axhline(e_o_l0["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"], color=C_OURS_L0, linestyle="--", linewidth=1.2, alpha=0.75, label="133 MB FP16 HQSeg (70.1%)")

    for bars, fw in ((qb1, "normal"), (qb2, "bold"), (qb3, "normal"), (qb4, "bold")):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 1.1, f"{hv:.1f}", ha="center", va="bottom", fontsize=10.2, fontweight=fw)

    ax.annotate(
        "+55.1 mIoU recovered (matches 133 MB FP16)",
        xy=(1 + 1.5 * wq, qat_hq[1] + 5.0),
        xytext=(0.82, 80.5),
        fontsize=10.5,
        fontweight="bold",
        color=C_OURS_L0,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_OURS_L0, lw=1.2),
    )
    ax.set_xticks(xq)
    ax.set_xticklabels(q_groups, fontsize=11.2)
    ax.set_ylabel("1-Click mIoU (%)", fontsize=11.8)
    ax.set_ylim(0, 105)
    style_ax(ax)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.8, ncol=3)
    fig.tight_layout(pad=0.5)
    fig.savefig(out_dir / "fig_s_qat_acc.pdf")
    fig.savefig(out_dir / "fig_s_qat_acc.png", dpi=240)
    plt.close(fig)

    # 7 & 8. Dedicated Speed Frontier & Dedicated Memory Footprint Frontier
    pts = [
        ("SAM 3 Teacher\n(3.45 GB, 48 img/s)", speed["sam3_teacher"]["encoder_throughput_img_per_s"], 3450.0, e_sam3["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"], C_SAM3, "*", 250, 12, -8, 12, -8),
        ("EfficientViT-SAM-L1 (SAM 1)", speed["efficientvit_sam_l1"]["encoder_throughput_img_per_s"], 182.1, e_b_l1["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"], C_SAM1, "s", 100, -155, 6, 12, 5),
        ("EfficientViT-SAM-L0 (SAM 1)", speed["efficientvit_sam_l0"]["encoder_throughput_img_per_s"], 133.0, e_b_l0["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"], C_SAM1, "o", 100, -172, -12, 12, -10),
        ("Ours L0 (FP16, 133 MB)", speed["efficientvit_sam_l0"]["encoder_throughput_img_per_s"], 133.0, e_o_l0["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"], C_OURS_L0, "o", 125, 12, 7, -145, 7),
        ("Ours L0 (INT8, 33.6 MB)", speed["efficientvit_sam_l0_bn_fused"]["encoder_throughput_img_per_s"], 33.6, e_qat8["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"], C_OURS_L1, "^", 120, -152, 4, -58, 10),
        ("Ours L0 (4-bit, 20.9 MB)", speed["efficientvit_sam_l0_bn_fused"]["encoder_throughput_img_per_s"], 20.9, e_qat4["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"], "#0B2545", "P", 135, 16, -6, 12, -4),
        ("Ours-Tiny B0 (4-bit, 4.7 MB)", speed["efficientvit_sam_b0_bn_fused"]["encoder_throughput_img_per_s"], 4.73, e_b0_4["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"], C_TINY_B0, "v", 130, -172, -18, -168, -18),
    ]

    # 7. Accuracy vs. Speed (No Pareto/Frontier claim)
    fig, axp1 = plt.subplots(figsize=(8.8, 4.35))
    for name, thr, mb, acc, col, mk, sz, dx1, dy1, dx2, dy2 in pts:
        axp1.scatter([thr], [acc], c=col, marker=mk, s=sz, edgecolors="#1A1A1A", linewidths=0.85, zorder=5)
        axp1.annotate(name, (thr, acc), xytext=(dx1, dy1), textcoords="offset points", fontsize=10.2, fontweight="bold" if "Ours" in name else "normal", color=col if "Ours" in name else "#222222")
    axp1.annotate(
        "15.9× faster than SAM 3\n(+13.7 mIoU)",
        xy=(710, 69.8),
        xytext=(88, 63.5),
        fontsize=10.8,
        fontweight="bold",
        color=C_OURS_L0,
        arrowprops=dict(arrowstyle="->", color=C_OURS_L0, lw=1.3, connectionstyle="arc3,rad=0.14"),
    )
    axp1.set_xscale("log")
    axp1.set_xlim(32, 3600)
    axp1.set_ylim(49, 74.5)
    axp1.set_xlabel("Encoder Throughput on NVIDIA H100 (images/s, log scale — Faster is Right)", fontsize=11.5)
    axp1.set_ylabel("HQSeg-44K 1-Click mIoU (%)", fontsize=11.5)
    style_ax(axp1, ygrid=True, xgrid=True)
    fig.tight_layout(pad=0.5)
    fig.savefig(out_dir / "fig_s_pareto_speed.pdf")
    fig.savefig(out_dir / "fig_s_pareto_speed.png", dpi=240)
    plt.close(fig)

    # 8. Accuracy vs. Model Size (No Pareto/Frontier claim)
    fig, axp2 = plt.subplots(figsize=(8.8, 4.35))
    for name, thr, mb, acc, col, mk, sz, dx1, dy1, dx2, dy2 in pts:
        axp2.scatter([mb], [acc], c=col, marker=mk, s=sz, edgecolors="#1A1A1A", linewidths=0.85, zorder=5)
        axp2.annotate(name, (mb, acc), xytext=(dx2, dy2), textcoords="offset points", fontsize=10.2, fontweight="bold" if "Ours" in name else "normal", color=col if "Ours" in name else "#222222")
    axp2.annotate(
        "165× smaller than SAM 3\n(+13.2 mIoU)",
        xy=(22.5, 69.4),
        xytext=(420, 63.2),
        fontsize=10.8,
        fontweight="bold",
        color="#0B2545",
        arrowprops=dict(arrowstyle="->", color="#0B2545", lw=1.3, connectionstyle="arc3,rad=-0.12"),
    )
    axp2.set_xscale("log")
    axp2.set_xlim(5600, 1.1)
    axp2.set_ylim(49, 74.5)
    axp2.set_xlabel("Serialized Checkpoint Size (MB, inverted log scale — Smaller is Right)", fontsize=11.5)
    axp2.set_ylabel("HQSeg-44K 1-Click mIoU (%)", fontsize=11.5)
    style_ax(axp2, ygrid=True, xgrid=True)
    fig.tight_layout(pad=0.5)
    fig.savefig(out_dir / "fig_s_pareto_size.pdf")
    fig.savefig(out_dir / "fig_s_pareto_size.png", dpi=240)
    plt.close(fig)

    print("Generated all 8 single-purpose CPU figures in", out_dir)


if __name__ == "__main__":
    main()
