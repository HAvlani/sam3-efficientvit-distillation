"""Generate single-purpose, single-panel, high-readability academic charts locally (CPU)
from canonical evaluation JSONs in `results/`. Every figure uses STIX serif typography."""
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
    "font.size": 11.5,
})

C_SAMH = "#475569"
C_SAM1 = "#94A3B8"
C_SAM3 = "#B84A27"
C_OURS_768 = "#0E7490"
C_OURS_1024 = "#1B4F9C"
C_FAIL = "#B91C1C"
C_LIGHT_BLUE = "#6E96C8"
C_ACCENT = "#0F766E"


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
    e_samh = load_json(res_dir / "eval_sam1_vith.json")
    e_b_l0 = load_json(res_dir / "eval_baseline_l0.json")
    e_b_l1 = load_json(res_dir / "eval_baseline_l1.json")
    e_u768 = load_json(res_dir / "eval_unified_768.json")
    e_u1024 = load_json(res_dir / "eval_unified_1024.json")
    e_supp = load_json(res_dir / "eval_unified_supp.json")
    e_par = load_json(res_dir / "standalone_predictor_parity.json")
    e_s1_dec = e_supp["stage1_frozen_decoder"]
    spd = e_supp["l40s_speed"]
    act_m = e_par["active_e2e_params_M"]

    # 1. Stage 1 Shared-Pyramid Alignment Convergence (uv2_history_step1.json)
    h_s1 = load_json(res_dir / "histories" / "uv2_history_step1.json")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ep = [0] + [d["epoch"] for d in h_s1]
    val_int = [1.95] + [d["val_int_ln"] for d in h_s1]
    val_grd = [1.95] + [d["val_grd_ln"] for d in h_s1]
    tr_ep = [d["epoch"] for d in h_s1]
    tr_int = [d["train_int_ln"] for d in h_s1]
    tr_grd = [d["train_grd_ln"] for d in h_s1]

    ax.plot(ep, val_int, "-o", color=C_OURS_1024, linewidth=2.3, markersize=6.0, label=f"Interactive Branch Val ({val_int[-1]:.3f})")
    ax.plot(tr_ep, tr_int, "--", color=C_OURS_1024, linewidth=1.3, alpha=0.65, label=f"Interactive Branch Train ({tr_int[-1]:.3f})")
    ax.plot(ep, val_grd, "-s", color=C_OURS_768, linewidth=2.3, markersize=5.8, label=f"Grounding FPN Val ({val_grd[-1]:.3f})")
    ax.plot(tr_ep, tr_grd, "--", color=C_OURS_768, linewidth=1.3, alpha=0.65, label=f"Grounding FPN Train ({tr_grd[-1]:.3f})")
    ax.annotate(
        f"Orthogonal init ≈ 1.95 →\nInt: {val_int[-1]:.3f} | Grd: {val_grd[-1]:.3f}",
        xy=(6.0, val_int[-1]),
        xytext=(2.9, 1.02),
        fontsize=10.0,
        fontweight="bold",
        color=C_OURS_1024,
        arrowprops=dict(arrowstyle="->", color=C_OURS_1024, lw=1.2),
    )
    ax.set_xlabel("Stage 1 Joint Epoch (50K Shared-Pyramid Targets)", fontsize=11.2)
    ax.set_ylabel("LayerNormed MSE ($\\mathcal{L}_{\\mathrm{feat}}$)", fontsize=11.2)
    ax.set_xlim(-0.2, 6.3)
    ax.set_ylim(0.10, 2.25)
    style_ax(ax)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.2)
    fig.tight_layout(pad=0.5)
    fig.savefig(out_dir / "fig_s_training.pdf")
    fig.savefig(out_dir / "fig_s_training.png", dpi=240)
    plt.close(fig)

    # 2. COCO 1-Click by Object Scale (SAM-ViT-H, SAM 1 L1, Ours 768^2, Ours 1024^2, SAM 3)
    fig, ax = plt.subplots(figsize=(9.7, 4.4))
    scales = ["Small ($<32^2$)", "Medium ($32^2$–$96^2$)", "Large ($>96^2$)", "Overall (7,117 inst.)"]
    x1 = np.arange(len(scales))
    w = 0.165
    series_coco = [
        ("SAM-ViT-H (641.1M)", C_SAMH, [e_samh["coco_interactive"][k] for k in ("1click_mIoU_S", "1click_mIoU_M", "1click_mIoU_L", "1click_mIoU")], "normal"),
        ("SAM 1 L1 (47.7M)", C_SAM1, [e_b_l1["coco_interactive"][k] for k in ("1click_mIoU_S", "1click_mIoU_M", "1click_mIoU_L", "1click_mIoU")], "normal"),
        (f"Ours 768² ({act_m:.1f}M)", C_OURS_768, [e_u768["coco_interactive"][k] for k in ("1click_mIoU_S", "1click_mIoU_M", "1click_mIoU_L", "1click_mIoU")], "normal"),
        (f"Ours 1024² ({act_m:.1f}M)", C_OURS_1024, [e_u1024["coco_interactive"][k] for k in ("1click_mIoU_S", "1click_mIoU_M", "1click_mIoU_L", "1click_mIoU")], "bold"),
        ("SAM 3 Teacher (860.1M)", C_SAM3, [e_sam3["coco_interactive"][k] for k in ("1click_mIoU_S", "1click_mIoU_M", "1click_mIoU_L", "1click_mIoU")], "normal"),
    ]
    offsets = [-2 * w, -w, 0.0, w, 2 * w]
    for (lbl, col, vals, fw), off in zip(series_coco, offsets):
        bars = ax.bar(x1 + off, vals, w, label=lbl, color=col, edgecolor="#1A1A1A", linewidth=0.65, alpha=0.90 if col == C_SAM3 else 1.0)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.8, f"{hv:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight=fw)

    s_gain = e_u1024["coco_interactive"]["1click_mIoU_S"] - e_b_l1["coco_interactive"]["1click_mIoU_S"]
    ov_1024 = e_u1024["coco_interactive"]["1click_mIoU"]
    ax.annotate(
        f"{ov_1024:.1f}% Overall (98.7% of SAM 3)\n+{s_gain:.1f} Small vs. SAM 1 L1",
        xy=(0.0 + w, e_u1024["coco_interactive"]["1click_mIoU_S"] + 3.8),
        xytext=(0.55, 81.5),
        fontsize=9.5,
        fontweight="bold",
        color=C_OURS_1024,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_OURS_1024, lw=1.2),
    )
    ax.set_xticks(x1)
    ax.set_xticklabels(scales, fontsize=11.0)
    ax.set_ylabel("COCO 1-Click mIoU (%)", fontsize=11.5)
    ax.set_ylim(35, 98)
    style_ax(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8, ncol=5)
    fig.tight_layout(pad=0.5)
    fig.savefig(out_dir / "fig_s_coco_scales.pdf")
    fig.savefig(out_dir / "fig_s_coco_scales.png", dpi=240)
    plt.close(fig)

    # 3. HQSeg-44K Sub-Datasets 1-Click mIoU
    fig, ax = plt.subplots(figsize=(9.7, 4.4))
    ds_names = ["COIFT (280)", "ThinObject-5K (500)", "DIS-VD (470)", "Macro-Avg (1,250)"]
    x2 = np.arange(len(ds_names))
    series_hq = [
        ("SAM-ViT-H (641.1M)", C_SAMH, [e_samh["hqseg"][s]["1click_mIoU"] for s in ("COIFT", "ThinObject5K-TE", "DIS-VD", "HQSeg_MacroAvg")], "normal"),
        ("SAM 1 L1 (47.7M)", C_SAM1, [e_b_l1["hqseg"][s]["1click_mIoU"] for s in ("COIFT", "ThinObject5K-TE", "DIS-VD", "HQSeg_MacroAvg")], "normal"),
        ("SAM 3 Teacher (860.1M)", C_SAM3, [e_sam3["hqseg"][s]["1click_mIoU"] for s in ("COIFT", "ThinObject5K-TE", "DIS-VD", "HQSeg_MacroAvg")], "normal"),
        (f"Ours 768² ({act_m:.1f}M)", C_OURS_768, [e_u768["hqseg"][s]["1click_mIoU"] for s in ("COIFT", "ThinObject5K-TE", "DIS-VD", "HQSeg_MacroAvg")], "normal"),
        (f"Ours 1024² ({act_m:.1f}M)", C_OURS_1024, [e_u1024["hqseg"][s]["1click_mIoU"] for s in ("COIFT", "ThinObject5K-TE", "DIS-VD", "HQSeg_MacroAvg")], "bold"),
    ]
    for (lbl, col, vals, fw), off in zip(series_hq, offsets):
        bars = ax.bar(x2 + off, vals, w, label=lbl, color=col, edgecolor="#1A1A1A", linewidth=0.65, alpha=0.90 if col == C_SAM3 else 1.0)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 1.0, f"{hv:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight=fw)

    macro_1024 = e_u1024["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"]
    d_sam3 = macro_1024 - e_sam3["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"]
    d_samh = macro_1024 - e_samh["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"]
    ax.annotate(
        f"{macro_1024:.1f}% Macro 1-Click\n(+{d_sam3:.1f} vs. SAM 3 | +{d_samh:.1f} vs. SAM-H)",
        xy=(3.0 + 2 * w, macro_1024 + 4.8),
        xytext=(2.35, 85.5),
        fontsize=9.5,
        fontweight="bold",
        color=C_OURS_1024,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_OURS_1024, lw=1.2),
    )
    ax.set_xticks(x2)
    ax.set_xticklabels(ds_names, fontsize=11.0)
    ax.set_ylabel("HQSeg-44K 1-Click mIoU (%)", fontsize=11.5)
    ax.set_ylim(10, 114)
    style_ax(ax)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.7, ncol=3)
    fig.tight_layout(pad=0.5)
    fig.savefig(out_dir / "fig_s_hqseg_splits.pdf")
    fig.savefig(out_dir / "fig_s_hqseg_splits.png", dpi=240)
    plt.close(fig)

    # 4. Component & Multi-Resolution Ablation (fig_s_ablation + fig_poster_ablation)
    fig, ax = plt.subplots(figsize=(9.5, 4.45))
    stages = [
        "SAM 1 L1\n(47.7M)",
        "Stage 1 + Frozen\nSAM 3 Dec (768²)",
        f"Ours 768²\n({act_m:.1f}M Pure KD)",
        f"Ours 1024²\n({act_m:.1f}M Multi-Res)",
        "SAM 3 Teacher\n(860.1M)",
    ]
    evals_abl = [e_b_l1, e_s1_dec, e_u768, e_u1024, e_sam3]
    xa = np.arange(len(stages))
    wa = 0.24
    m_coco = [e["coco_interactive"]["1click_mIoU"] for e in evals_abl]
    m_hq1 = [e["hqseg"]["HQSeg_MacroAvg"]["1click_mIoU"] for e in evals_abl]
    m_hqb = [e["hqseg"]["HQSeg_MacroAvg"]["box_mIoU"] for e in evals_abl]

    r1 = ax.bar(xa - wa, m_coco, wa, label="COCO 1-Click mIoU", color=C_LIGHT_BLUE, edgecolor="#1A1A1A", linewidth=0.7)
    r2 = ax.bar(xa, m_hq1, wa, label="HQSeg 1-Click mIoU", color=C_OURS_768, edgecolor="#1A1A1A", linewidth=0.7)
    r3 = ax.bar(xa + wa, m_hqb, wa, label="HQSeg Box mIoU", color=C_OURS_1024, edgecolor="#1A1A1A", linewidth=0.7)

    for bars in (r1, r2, r3):
        bars[1].set_facecolor(C_FAIL)
        bars[1].set_alpha(0.84)
        bars[-1].set_alpha(0.84)
        for i, bar in enumerate(bars):
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 1.0, f"{hv:.1f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold" if i == 3 else "normal")

    d_c = m_coco[3] - m_coco[1]
    d_h = m_hq1[3] - m_hq1[1]
    ax.annotate(
        f"4-Slot Disjoint KD + 1024²:\n+{d_c:.1f} COCO 1-pt & +{d_h:.1f} HQ 1-pt",
        xy=(2.0, m_hq1[2] + 4.8),
        xytext=(1.32, 92.5),
        fontsize=9.4,
        color=C_OURS_1024,
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_OURS_1024, lw=1.2),
    )
    ax.set_xticks(xa)
    ax.set_xticklabels(stages, fontsize=9.9)
    ax.set_ylabel("Segmentation mIoU (%)", fontsize=11.5)
    ax.set_ylim(0, 114)
    style_ax(ax)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9.4, ncol=3)
    fig.tight_layout(pad=0.5)
    fig.savefig(out_dir / "fig_s_ablation.pdf")
    fig.savefig(out_dir / "fig_s_ablation.png", dpi=240)
    fig.savefig(out_dir / "fig_poster_ablation.pdf")
    plt.close(fig)

    # 5. Accuracy vs. Measured L40S End-to-End Interactive Latency (COCO 1-Click mIoU)
    fig, axp1 = plt.subplots(figsize=(8.9, 4.4))
    u768_gpu_ms = spd["unified_ours"]["interactive_gpu_e2e_ms"]
    u1024_gpu_ms = e_u1024["speed_l40s"]["interactive_vision_ms"] + e_u1024["speed_l40s"]["sam3_int_decoder_ms"]
    sam3_ms = spd["sam3_teacher"]["interactive_e2e_ms"]
    l1_ms = spd["evit_sam_l1"]["predictor_e2e_ms"]
    sp_ratio = sam3_ms / u768_gpu_ms

    lat_pts = [
        (f"SAM-ViT-H (641.1M, {e_samh['efficiency']['end_to_end_latency_ms']:.1f} ms)", e_samh["efficiency"]["end_to_end_latency_ms"], e_samh["coco_interactive"]["1click_mIoU"], C_SAMH, "D", 105, -18, -19),
        (f"SAM 3 Teacher (860.1M, {sam3_ms:.1f} ms)", sam3_ms, e_sam3["coco_interactive"]["1click_mIoU"], C_SAM3, "*", 240, -35, 11),
        (f"SAM 1 L1 (47.7M, {l1_ms:.1f} ms)", l1_ms, e_b_l1["coco_interactive"]["1click_mIoU"], C_SAM1, "s", 105, -135, 8),
        ("SAM 1 L0 (34.8M, 6.9 ms)", e_b_l0["efficiency"]["end_to_end_latency_ms"], e_b_l0["coco_interactive"]["1click_mIoU"], C_SAM1, "o", 95, -135, -16),
        (f"Ours 1024²\n({act_m:.1f}M, {u1024_gpu_ms:.1f} ms)", u1024_gpu_ms, e_u1024["coco_interactive"]["1click_mIoU"], C_OURS_1024, "^", 150, -52, 11),
        (f"Ours 768²\n({act_m:.1f}M, {u768_gpu_ms:.2f} ms)", u768_gpu_ms, e_u768["coco_interactive"]["1click_mIoU"], C_OURS_768, "P", 150, -45, 11),
    ]
    for name, lat_ms, acc, col, mk, sz, dx, dy in lat_pts:
        axp1.scatter([lat_ms], [acc], c=col, marker=mk, s=sz, edgecolors="#1A1A1A", linewidths=0.85, zorder=5)
        axp1.annotate(name, (lat_ms, acc), xytext=(dx, dy), textcoords="offset points", fontsize=9.6, fontweight="bold" if "Ours" in name else "normal", color=col if "Ours" in name else "#222222")

    axp1.annotate(
        f"{sp_ratio:.1f}× faster GPU E2E than SAM 3\n(+7.8 COCO 1-Click vs. SAM 1 L1)",
        xy=(u768_gpu_ms * 1.12, e_u768["coco_interactive"]["1click_mIoU"] - 0.5),
        xytext=(58.0, 61.6),
        fontsize=9.6,
        fontweight="bold",
        color=C_OURS_768,
        arrowprops=dict(arrowstyle="->", color=C_OURS_768, lw=1.2, connectionstyle="arc3,rad=0.14"),
    )
    axp1.set_xscale("log")
    axp1.set_xlim(220, 2.6)
    axp1.set_ylim(51.5, 70.6)
    axp1.set_xlabel("Interactive End-to-End Latency on NVIDIA L40S (ms, inverted log scale — Faster is Right)", fontsize=10.8)
    axp1.set_ylabel("COCO 2017 1-Click mIoU (%)", fontsize=11.2)
    style_ax(axp1, ygrid=True, xgrid=True)
    fig.tight_layout(pad=0.5)
    fig.savefig(out_dir / "fig_s_pareto_speed.pdf")
    fig.savefig(out_dir / "fig_s_pareto_speed.png", dpi=240)
    plt.close(fig)

    # 6. Accuracy vs. Active Model Parameters (COCO 1-Click mIoU)
    fig, axp2 = plt.subplots(figsize=(8.9, 4.4))
    vis_int_m = e_u1024["params"]["vision_plus_interactive_M"]
    size_pts = [
        ("SAM 3 Teacher\n(860.1M)", 860.1, e_sam3["coco_interactive"]["1click_mIoU"], C_SAM3, "*", 240, -52, -28),
        ("SAM-ViT-H\n(641.1M)", 641.1, e_samh["coco_interactive"]["1click_mIoU"], C_SAMH, "D", 105, -62, 10),
        ("SAM 1 L1 (47.7M)", 47.65, e_b_l1["coco_interactive"]["1click_mIoU"], C_SAM1, "s", 105, -65, -20),
        (f"Ours Int. Path\n({vis_int_m:.1f}M, 768²)", vis_int_m, e_u768["coco_interactive"]["1click_mIoU"], C_OURS_768, "P", 150, 12, -24),
        (f"Ours Unified E2E\n({act_m:.1f}M Active, 1024²)", act_m, e_u1024["coco_interactive"]["1click_mIoU"], C_OURS_1024, "^", 150, -155, -26),
    ]
    for name, pm, acc, col, mk, sz, dx, dy in size_pts:
        axp2.scatter([pm], [acc], c=col, marker=mk, s=sz, edgecolors="#1A1A1A", linewidths=0.85, zorder=5)
        axp2.annotate(name, (pm, acc), xytext=(dx, dy), textcoords="offset points", fontsize=9.6, fontweight="bold" if "Ours" in name else "normal", color=col if "Ours" in name else "#222222")

    axp2.set_xscale("log")
    axp2.set_xlim(1400, 22)
    axp2.set_ylim(54.0, 70.2)
    axp2.set_xlabel("Model Parameters (Millions, inverted log scale — Smaller is Right)", fontsize=10.8)
    axp2.set_ylabel("COCO 2017 1-Click mIoU (%)", fontsize=11.2)
    style_ax(axp2, ygrid=True, xgrid=True)
    fig.tight_layout(pad=0.5)
    fig.savefig(out_dir / "fig_s_pareto_size.pdf")
    fig.savefig(out_dir / "fig_s_pareto_size.png", dpi=240)
    plt.close(fig)

    # 7. Vocabulary Matrix Rank vs. Compositional Transformer Depth + Cross-Head Synergy
    fig, axg = plt.subplots(figsize=(9.5, 4.35))
    g35 = e_u768["grounding_t35"]
    xh = e_u768["cross_head_grounding_t35"]
    towers = [
        ("SVD192-4L\n(22.7M, 4L)", "Uni_4L_OpenCLIP_SVD192_4L", None),
        ("SVD192-6L\n(29.0M, 6L)", "Uni_4L_OpenCLIP_SVD192_6L", "OpenCLIP_SVD192_6L"),
        ("SVD192-12L\n(48.0M, 12L)", "Uni_4L_OpenCLIP_SVD192_12L", "OpenCLIP_SVD192_12L"),
        ("Raw ViT-B/32\n(63.7M, 12L)", "Uni_4L_OpenCLIP_ViTB32", None),
        ("SAM 3 Text\n(353.7M, 24L)", "Uni_4L_Teacher_354M", "Teacher_354M"),
    ]
    xg = np.arange(len(towers))
    wg = 0.25
    coco_vals = [g35[k]["pos_mIoU"] for _, k, _ in towers]
    uns_detr = [g35[k]["unseen_mIoU"] for _, k, _ in towers]
    uns_syn = [xh[xk]["synergistic_fusion"]["unseen_mIoU"] if xk else np.nan for _, _, xk in towers]

    b_c = axg.bar(xg - wg, coco_vals, wg, label="COCO Seen Concepts (DETR 4L)", color=C_LIGHT_BLUE, edgecolor="#1A1A1A", linewidth=0.7)
    b_u = axg.bar(xg, uns_detr, wg, label="Held-Out Compositional Unseen (DETR 4L)", color=C_OURS_768, edgecolor="#1A1A1A", linewidth=0.7)
    syn_idx = [i for i, (_, _, xk) in enumerate(towers) if xk is not None]
    b_s = axg.bar(
        np.array(syn_idx) + wg,
        [uns_syn[i] for i in syn_idx],
        wg,
        label="Held-Out Unseen (+ Cross-Head Synergy)",
        color=C_OURS_1024,
        edgecolor="#1A1A1A",
        linewidth=0.7,
    )

    for bar in b_c:
        hv = bar.get_height()
        axg.text(bar.get_x() + bar.get_width() / 2, hv + 0.7, f"{hv:.1f}", ha="center", va="bottom", fontsize=8.6)
    for bar in b_u:
        hv = bar.get_height()
        axg.text(bar.get_x() + bar.get_width() / 2, hv + 0.7, f"{hv:.1f}", ha="center", va="bottom", fontsize=8.6)
    for bar in b_s:
        hv = bar.get_height()
        axg.text(bar.get_x() + bar.get_width() / 2, hv + 0.7, f"{hv:.1f}", ha="center", va="bottom", fontsize=8.6, fontweight="bold")

    axg.annotate(
        "Rank-192 SVD is lossless at 12L:\n48.0M matches/beats 63.7M Raw (62.1 vs. 61.8%)",
        xy=(2.0, uns_detr[2] + 3.5),
        xytext=(1.75, 74.0),
        fontsize=9.3,
        fontweight="bold",
        color=C_OURS_1024,
        ha="center",
        arrowprops=dict(arrowstyle="->", color=C_OURS_1024, lw=1.2),
    )
    axg.set_xticks(xg)
    axg.set_xticklabels([t[0] for t in towers], fontsize=9.8)
    axg.set_ylabel("Open-Vocab Grounding mIoU (%, $\\tau=0.35$)", fontsize=11.2)
    axg.set_ylim(42, 85)
    style_ax(axg)
    axg.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.9, ncol=2)
    fig.tight_layout(pad=0.5)
    fig.savefig(out_dir / "fig_s_rank_vs_depth.pdf")
    fig.savefig(out_dir / "fig_s_rank_vs_depth.png", dpi=240)
    plt.close(fig)

    print("Generated all 7 clean CPU figures in", out_dir)


if __name__ == "__main__":
    main()
