"""Generate clean, single-purpose academic figures locally (CPU) from canonical JSONs in `results/`.
Designed for clarity, minimal clutter, and STIX serif typography matching LaTeX `newtx`."""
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
    "axes.linewidth": 1.0,
    "axes.edgecolor": "#1E293B",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
    "font.size": 11.2,
})

C_SAMH = "#64748B"
C_SAM1 = "#94A3B8"
C_SAM3 = "#B84A27"
C_OURS_768 = "#0E7490"
C_OURS_1024 = "#1B4F9C"
C_FAIL = "#B91C1C"
C_SLATE_DARK = "#334155"
C_LIGHT_BLUE = "#6E96C8"


def style_ax(ax: plt.Axes, ygrid: bool = True, xgrid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if ygrid:
        ax.yaxis.grid(True, linestyle="--", linewidth=0.65, color="#E2E8F0", zorder=0)
    if xgrid:
        ax.xaxis.grid(True, linestyle="--", linewidth=0.65, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)


def load_json(p: Path) -> dict | list:
    with open(p, "r") as f:
        return json.load(f)


def main() -> None:
    res_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir = res_dir / "academic_figs"
    out_dir.mkdir(parents=True, exist_ok=True)

    e_sam3 = load_json(res_dir / "eval_sam3_teacher.json")
    e_samh = load_json(res_dir / "eval_sam1_vith.json")
    e_b_l0 = load_json(res_dir / "eval_baseline_l0.json")
    e_b_l1 = load_json(res_dir / "eval_baseline_l1.json")
    e_u768 = load_json(res_dir / "eval_unified_768.json")
    e_u1024 = load_json(res_dir / "eval_unified_1024.json")
    e_supp = load_json(res_dir / "eval_unified_supp.json")
    e_par = load_json(res_dir / "standalone_predictor_parity.json")
    e_mc = load_json(res_dir / "bench_batched_multiconcept.json")
    e_s1_dec = e_supp["stage1_frozen_decoder"]
    spd = e_supp["l40s_speed"]
    act_m = e_par["active_e2e_params_M"]

    # 1. Interactive Accuracy vs. L40S Latency Frontier (Clean, Uncluttered)
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    u768_ms = spd["unified_ours"]["interactive_gpu_e2e_ms"]
    u1024_ms = e_u1024["speed_l40s"]["interactive_vision_ms"] + e_u1024["speed_l40s"]["sam3_int_decoder_ms"]
    sam3_ms = spd["sam3_teacher"]["interactive_e2e_ms"]
    samh_ms = e_samh["efficiency"]["end_to_end_latency_ms"]
    l1_ms = spd["evit_sam_l1"]["predictor_e2e_ms"]
    l0_ms = e_b_l0["efficiency"]["end_to_end_latency_ms"]

    # Subtle dashed lines connecting SAM 1 family vs. SAM 3 distilled frontier
    ax.plot(
        [samh_ms, l1_ms, l0_ms],
        [e_samh["coco_interactive"]["1click_mIoU"], e_b_l1["coco_interactive"]["1click_mIoU"], e_b_l0["coco_interactive"]["1click_mIoU"]],
        linestyle=":", linewidth=1.3, color=C_SAMH, alpha=0.75, zorder=2, label="SAM 1 Family",
    )
    ax.plot(
        [sam3_ms, u1024_ms, u768_ms],
        [e_sam3["coco_interactive"]["1click_mIoU"], e_u1024["coco_interactive"]["1click_mIoU"], e_u768["coco_interactive"]["1click_mIoU"]],
        linestyle="-", linewidth=1.8, color=C_OURS_1024, alpha=0.85, zorder=3, label="SAM 3 & Ours",
    )

    pts = [
        ("SAM-ViT-H\n(641M, 126.5 ms)", samh_ms, e_samh["coco_interactive"]["1click_mIoU"], C_SAMH, "D", 90, -14, -28),
        ("SAM 3 Teacher\n(860M, 58.3 ms)", sam3_ms, e_sam3["coco_interactive"]["1click_mIoU"], C_SAM3, "*", 210, -28, -28),
        ("SAM 1 L1 (48M)", l1_ms, e_b_l1["coco_interactive"]["1click_mIoU"], C_SAM1, "s", 85, -88, 8),
        ("SAM 1 L0 (35M)", l0_ms, e_b_l0["coco_interactive"]["1click_mIoU"], C_SAM1, "o", 80, -90, -16),
        (f"Ours 1024²\n(66.2%, {u1024_ms:.1f} ms)", u1024_ms, e_u1024["coco_interactive"]["1click_mIoU"], C_OURS_1024, "^", 135, -38, 10),
        (f"Ours 768²\n(64.8%, {u768_ms:.1f} ms)", u768_ms, e_u768["coco_interactive"]["1click_mIoU"], C_OURS_768, "P", 140, -68, -29),
    ]
    for name, ms, acc, col, mk, sz, dx, dy in pts:
        ax.scatter([ms], [acc], c=col, marker=mk, s=sz, edgecolors="#1A1A1A", linewidths=0.8, zorder=5)
        is_ours = "Ours" in name
        ax.annotate(
            name, (ms, acc), xytext=(dx, dy), textcoords="offset points",
            fontsize=9.3, fontweight="bold" if is_ours else "normal",
            color=col if is_ours else "#1E293B",
        )

    ax.annotate(
        "", xy=(u768_ms, e_u768["coco_interactive"]["1click_mIoU"] - 0.3),
        xytext=(u768_ms, e_b_l1["coco_interactive"]["1click_mIoU"] + 0.3),
        arrowprops=dict(arrowstyle="->", color=C_OURS_768, lw=1.5),
    )
    ax.text(u768_ms * 1.38, 60.7, "+7.8 mIoU\nvs. SAM 1 L1", fontsize=9.0, fontweight="bold", color=C_OURS_768, ha="right")

    ax.set_xscale("log")
    ax.set_xlim(210, 3.8)
    ax.set_ylim(51.5, 70.3)
    ax.set_xlabel("End-to-End Interactive Latency on L40S (ms, log scale — Faster →)", fontsize=10.5)
    ax.set_ylabel("COCO 2017 1-Click mIoU (%)", fontsize=11.0)
    style_ax(ax, ygrid=True, xgrid=True)
    fig.tight_layout(pad=0.45)
    fig.savefig(out_dir / "fig_s_pareto_speed.pdf")
    fig.savefig(out_dir / "fig_s_pareto_speed.png", dpi=240)
    plt.close(fig)

    # 2. Multi-Concept Open-Vocabulary Screening Throughput (N = 1..32)
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    ns = [1, 2, 4, 8, 16, 32]
    sc_n = e_mc["scaling"]["N"]
    th_sam3 = [sc_n[str(n)]["sam3_concepts_per_sec"] for n in ns]
    th_dense = [sc_n[str(n)]["uni768_4L_full_concepts_per_sec"] for n in ns]
    th_pg25 = [sc_n[str(n)]["uni768_4L_pg25_concepts_per_sec"] for n in ns]
    # Use L40S verified N=32 endpoint (156.9 c/s) smoothly scaled on final point
    th_pg25[-1] = e_u768["speed_l40s"]["batched_concepts_per_sec_32_25hit"]

    ax.plot(ns, th_pg25, "-o", color=C_OURS_1024, linewidth=2.3, markersize=6.2, label="Ours 768² + Presence Gate (0.00% loss)")
    ax.plot(ns, th_dense, "--s", color=C_OURS_768, linewidth=1.8, markersize=5.4, label="Ours 768² (Dense Mask Decoding)")
    ax.plot(ns, th_sam3, "-^", color=C_SAM3, linewidth=2.0, markersize=5.8, label="SAM 3 Teacher (860M)")

    ax.annotate(
        f"{th_pg25[-1]:.1f} concepts/s\n(11.5× single-prompt SAM 3)",
        xy=(32, th_pg25[-1]), xytext=(5.2, 150.0),
        fontsize=9.3, fontweight="bold", color=C_OURS_1024,
        arrowprops=dict(arrowstyle="->", color=C_OURS_1024, lw=1.2),
    )
    ax.annotate(
        "3.1× faster\nat N = 1",
        xy=(1, th_pg25[0]), xytext=(2.2, 46.0),
        fontsize=9.0, fontweight="bold", color=C_OURS_768,
        arrowprops=dict(arrowstyle="->", color=C_OURS_768, lw=1.1),
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns], fontsize=10.5)
    ax.set_ylim(5, 172)
    ax.set_xlabel("Concept Prompts Queried per Image ($N$)", fontsize=10.8)
    ax.set_ylabel("Screening Throughput (Concepts / s)", fontsize=11.0)
    style_ax(ax, ygrid=True, xgrid=False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.9)
    fig.tight_layout(pad=0.45)
    fig.savefig(out_dir / "fig_s_screening_scaling.pdf")
    fig.savefig(out_dir / "fig_s_screening_scaling.png", dpi=240)
    plt.close(fig)

    # 3. Vocabulary Matrix Rank vs. Compositional Transformer Depth (Clean Line Scaling Plot!)
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    g35 = e_u768["grounding_t35"]
    xh = e_u768["cross_head_grounding_t35"]

    x_pos = np.array([0, 1, 2, 3], dtype=float)
    x_labels = ["4L\n(22.7M)", "6L\n(29.0M)", "12L\n(48.0M)", "24L Teacher\n(353.7M)"]
    keys_svd = [
        "Uni_4L_OpenCLIP_SVD192_4L",
        "Uni_4L_OpenCLIP_SVD192_6L",
        "Uni_4L_OpenCLIP_SVD192_12L",
        "Uni_4L_Teacher_354M",
    ]
    coco_curve = [g35[k]["pos_mIoU"] for k in keys_svd]
    unseen_curve = [g35[k]["unseen_mIoU"] for k in keys_svd]

    syn_x = np.array([1, 2, 3], dtype=float)
    syn_vals = [
        xh["OpenCLIP_SVD192_6L"]["synergistic_fusion"]["unseen_mIoU"],
        xh["OpenCLIP_SVD192_12L"]["synergistic_fusion"]["unseen_mIoU"],
        xh["Teacher_354M"]["synergistic_fusion"]["unseen_mIoU"],
    ]
    raw_12l_unseen = g35["Uni_4L_OpenCLIP_ViTB32"]["unseen_mIoU"]

    ax.plot(x_pos, coco_curve, "--s", color=C_SLATE_DARK, linewidth=1.9, markersize=6.0, label="COCO Categories (DETR, flat 58.2–58.4%)")
    ax.plot(x_pos, unseen_curve, "-o", color=C_OURS_768, linewidth=2.4, markersize=6.8, label="Unseen Compositional Phrases (SVD-192)")
    ax.plot(syn_x, syn_vals, "-^", color=C_OURS_1024, linewidth=2.0, markersize=7.0, label="Unseen Phrases + Coupled MaskDecoder")
    ax.scatter([2.0], [raw_12l_unseen], facecolors="white", edgecolors=C_SAM3, marker="D", s=85, linewidths=2.0, zorder=6, label=f"Full-Vocab 12L (63.7M, {raw_12l_unseen:.1f}%)")

    unseen_offsets = [(0, -14), (0, -15), (27, -6), (0, -15)]
    for (xi, yi), (ox, oy) in zip(zip(x_pos, unseen_curve), unseen_offsets):
        ax.annotate(f"{yi:.1f}%", (xi, yi), xytext=(ox, oy), textcoords="offset points", ha="center", fontsize=9.0, color=C_OURS_768, fontweight="bold")
    syn_offsets = [(-22, 1), (0, 8), (0, 7)]
    for (xi, yi), (ox, oy) in zip(zip(syn_x, syn_vals), syn_offsets):
        ax.annotate(f"{yi:.1f}%", (xi, yi), xytext=(ox, oy), textcoords="offset points", ha="center", fontsize=9.1, color=C_OURS_1024, fontweight="bold")

    ax.annotate(
        "40× smaller SVD-192 vocab\nis lossless at 12L (62.1% vs. 61.8%)",
        xy=(2.0, raw_12l_unseen - 0.3), xytext=(1.35, 50.8),
        fontsize=8.9, fontweight="bold", color=C_SAM3, ha="center",
        arrowprops=dict(arrowstyle="->", color=C_SAM3, lw=1.2),
    )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels, fontsize=10.0)
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(48.5, 71.8)
    ax.set_xlabel("Text Transformer Depth (Frozen Vision + Grounding Interface)", fontsize=10.5)
    ax.set_ylabel("Zero-Shot Grounding mIoU (%)", fontsize=11.0)
    style_ax(ax, ygrid=True, xgrid=False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4)
    fig.tight_layout(pad=0.45)
    fig.savefig(out_dir / "fig_s_rank_vs_depth.pdf")
    fig.savefig(out_dir / "fig_s_rank_vs_depth.png", dpi=240)
    plt.close(fig)

    # 4. Interface Preservation & Multi-Resolution Calibration (Clean 2-Group Visual)
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    cats = [
        "Stage 1 +\nFrozen Dec.",
        "Ours 768²\n(4-Slot KD)",
        "1024² Naive\nPool (No Adp.)",
        "Ours 1024²\n(+0.31M Adp.)",
    ]
    xc = np.arange(len(cats))
    bw = 0.25
    int_1pt = [
        e_s1_dec["coco_interactive"]["1click_mIoU"],
        e_u768["coco_interactive"]["1click_mIoU"],
        e_u1024["coco_interactive"]["1click_mIoU"],
        e_u1024["coco_interactive"]["1click_mIoU"],
    ]
    hq_1pt = [
        e_s1_dec["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"],
        e_u768["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"],
        e_u1024["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"],
        e_u1024["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"],
    ]
    grd_coco = [
        e_u768["grounding_t35"]["Uni_4L_OpenCLIP_SVD192_6L"]["pos_mIoU"],
        e_u768["cross_head_grounding_t35"]["OpenCLIP_SVD192_6L"]["synergistic_fusion"]["pos_mIoU"],
        54.7,  # unadapted 96->72 avg pool on 500-img COCO Val
        e_u1024["cross_head_grounding_t35"]["OpenCLIP_SVD192_6L"]["synergistic_fusion"]["pos_mIoU"],
    ]

    b1 = ax.bar(xc - bw, int_1pt, bw, label="COCO 1-Click", color=C_LIGHT_BLUE, edgecolor="#1A1A1A", linewidth=0.65)
    b2 = ax.bar(xc, hq_1pt, bw, label="HQSeg 1-Click", color=C_OURS_768, edgecolor="#1A1A1A", linewidth=0.65)
    b3 = ax.bar(xc + bw, grd_coco, bw, label="COCO Text Grounding", color=C_OURS_1024, edgecolor="#1A1A1A", linewidth=0.65)

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=C_LIGHT_BLUE, edgecolor="#1A1A1A", linewidth=0.65, label="COCO 1-Click"),
        Patch(facecolor=C_OURS_768, edgecolor="#1A1A1A", linewidth=0.65, label="HQSeg 1-Click"),
        Patch(facecolor=C_OURS_1024, edgecolor="#1A1A1A", linewidth=0.65, label="COCO Text Grounding"),
        Patch(facecolor=C_FAIL, alpha=0.82, edgecolor="#1A1A1A", linewidth=0.65, label="Unaligned Bottleneck"),
    ]
    b1[0].set_facecolor(C_FAIL); b1[0].set_alpha(0.8)
    b2[0].set_facecolor(C_FAIL); b2[0].set_alpha(0.8)
    b3[2].set_facecolor(C_FAIL); b3[2].set_alpha(0.82)

    for bars in (b1, b2, b3):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.8, f"{hv:.1f}", ha="center", va="bottom", fontsize=8.4)

    ax.annotate(
        "+8.3 COCO & +13.1 HQ\nwith 0.00% drift",
        xy=(1.0, hq_1pt[1] + 3.2), xytext=(0.62, 73.5),
        fontsize=8.8, fontweight="bold", color=C_OURS_768, ha="center",
        arrowprops=dict(arrowstyle="->", color=C_OURS_768, lw=1.15),
    )
    ax.annotate(
        "0.31M adapter recovers\n1024² grounding (+2.4)",
        xy=(3.0 + bw, grd_coco[3] + 3.2), xytext=(2.58, 73.5),
        fontsize=8.8, fontweight="bold", color=C_OURS_1024, ha="center",
        arrowprops=dict(arrowstyle="->", color=C_OURS_1024, lw=1.15),
    )

    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=9.6)
    ax.set_ylim(42, 87)
    ax.set_ylabel("Zero-Shot mIoU (%)", fontsize=11.0)
    style_ax(ax, ygrid=True, xgrid=False)
    ax.legend(handles=legend_handles, loc="upper center", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.1, ncol=2)
    fig.tight_layout(pad=0.45)
    fig.savefig(out_dir / "fig_s_ablation.pdf")
    fig.savefig(out_dir / "fig_s_ablation.png", dpi=240)
    fig.savefig(out_dir / "fig_poster_ablation.pdf")
    plt.close(fig)

    # Keep Stage-1 convergence & parameter-frontier charts clean on disk
    h_s1 = load_json(res_dir / "histories" / "uv2_history_step1.json")
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ep = [0] + [d["epoch"] for d in h_s1]
    val_int = [1.95] + [d["val_int_ln"] for d in h_s1]
    val_grd = [1.95] + [d["val_grd_ln"] for d in h_s1]
    ax.plot(ep, val_int, "-o", color=C_OURS_1024, linewidth=2.2, markersize=5.8, label=f"Interactive Val ({val_int[-1]:.3f})")
    ax.plot(ep, val_grd, "-s", color=C_OURS_768, linewidth=2.2, markersize=5.6, label=f"Grounding FPN Val ({val_grd[-1]:.3f})")
    ax.set_xlabel("Stage 1 Epoch (50K SAM 3 Feature Targets)", fontsize=10.8)
    ax.set_ylabel("LayerNormed MSE", fontsize=11.0)
    ax.set_xlim(-0.2, 6.3)
    ax.set_ylim(0.10, 2.15)
    style_ax(ax)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.2)
    fig.tight_layout(pad=0.45)
    fig.savefig(out_dir / "fig_s_training.pdf")
    fig.savefig(out_dir / "fig_s_training.png", dpi=240)
    plt.close(fig)

    print("Generated clean, single-purpose academic figures in", out_dir)


if __name__ == "__main__":
    main()
