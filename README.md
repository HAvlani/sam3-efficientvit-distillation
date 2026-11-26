# Distilling SAM 3 into Unified Dual-Modality EfficientViT-SAM

**Authors:** Nicole Lipschitz, Arjun Melwani, Harshil Avlani (MIT)

Unified distillation of **SAM 3** (`860.1M` params) into a single compact dual-modality **EfficientViT-SAM** system supporting both **interactive click/box segmentation** and **open-vocabulary text-prompted concept segmentation** from **one bit-exact shared `38.0M` `EfficientViT-L1` trunk**. Combined with two task-exclusive necks (`5.6M` interactive `SamNeck` and `11.3M` `FastGroundingFPNNeck` → `54.9M` vision stack, `8.4×` smaller than SAM 3's `461.8M` vision stack), SAM 3's 100%-frozen `6E/4D` grounding head (`21.8M`) with bit-exact batched presence gating, and a distilled open-vocabulary text tower (`35.2M`–`63.7M`), the complete end-to-end unified model spans **`111.9M`–`140.4M` parameters (`6.1×`–`7.7×` smaller than SAM 3)**—complemented by a `34.8M` interactive-only `EfficientViT-SAM-L0` throughput variant (`761.6` img/s on H100).

---

## Architecture Overview

1. **Stage 1 — Joint Offline Feature Alignment:** Align the shared `38.0M` `EfficientViT-L1` trunk and both task-exclusive necks on `50K` cached FP16 SAM 3 interactive (`64×64`) and grounding (`72×72` `fpn[2]`) maps (`0.45%` of SA-1B), followed by FP32 BatchNorm recalibration.
2. **Stage 2 — Symmetric Frozen-Trunk Adaptation:** Lock all `38.0M` shared trunk parameters bit-for-bit (`0` modified tensors) and adapt:
   - **Interactive branch (`SamNeck` + `4.1M` decoder):** Confidence-filtered (`IoU >= 0.80`) soft-logit (`τ=2`) + `128×128` crop + 3-click mask distillation.
   - **Text-grounding branch (`FastGroundingFPNNeck`):** Neck-only calibration through SAM 3's **100%-frozen** grounding head (eliminating open-vocabulary forgetting).
3. **Independent Text-Encoder Distillation:** Distill SAM 3's `353.7M` 24-layer `VETextEncoder` on `120K` leak-free noun phrases (`0` substring overlap with unseen eval prompts) into frozen low-rank SVD transformers (`SVD192-2L` `35.2M`, `SVD256-4L` `63.6M`) or `OpenCLIP ViT-B/32 + MLP` (`63.7M`).
4. **Zero-Retraining Inference Optimizations:** Selective `2.5×` crop-and-zoom on small boxes (`<64 px`), 4-layer DETR decoder early-exit (`6E/4D`) + threshold calibration (`τ=0.28–0.35`), and bit-exact batched multi-concept presence gating (`0.000%` mIoU loss).

---

## Headline Results

### 1. Interactive Geometric Segmentation (Zero-Shot COCO 2017 & HQSeg-44K, H100 FP16)

| Model | Params | H100 Latency | H100 Img/s | COCO AP | COCO 1-pt | COCO Large | HQSeg Box | HQSeg 1-pt | HQSeg BIoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SAM 3 (Teacher) | 860.1M | 29.5 ms | 47.9 | 46.9 | 67.1 | 67.6 | 79.5 | 56.4 | 49.6 |
| EfficientViT-SAM-L0 (SAM 1) | 34.8M | 8.8 ms | 761.6 | **45.7** | 55.6 | 62.3 | 78.2 | 57.4 | 48.7 |
| **Ours-L0 (Interactive, SAM 3)** | **34.8M** | **8.8 ms** | **761.6** | 42.7* | **58.8** (+3.2) | **74.8** (+12.5) | **79.8** (+1.6) | **71.6** (+14.2) | **60.6** (+11.9) |
| EfficientViT-SAM-L1 (SAM 1) | 47.7M | 10.4 ms | 626.6 | **46.2** | 57.0 | 64.2 | 78.9 | 58.1 | 49.9 |
| **Unified Dual-Neck L1 @ 768²** | **47.7M**† | 10.4 ms | 626.6 | 43.7* | **60.3** (+3.3) | **75.1** (+10.9) | **80.3** (+1.4) | **72.3** (+14.2) | **62.0** (+12.1) |
| Unified Dual-Neck L1 @ 1024² | 47.7M† | 10.4 ms | 626.6 | 39.2 (base) | 59.5 (+2.5) | 74.1 (+9.9) | 79.0 (+0.1) | 71.6 (+13.5) | 60.8 (+10.9) |

*\*Full-frame COCO AP is `38.9` (`Ours-L0`) and `39.2` (`Unified L1`); zero-retraining selective `2.5×` crop-and-zoom on boxes `<64 px` (`+6.5`/`+8.1 ms`/crop L40S) yields `42.7` / `43.7` AP (`26.0` / `27.3` `AP_S`).*
*†Active interactive pathway inside the `54.9M` unified dual-neck vision stack sharing a bit-exact `38.0M` trunk (`80.6%` HQSeg 3-click at `768²`).*

### 2. Open-Vocabulary Concept Segmentation & End-to-End Compression (500 COCO Val + 600 Unseen Prompts, L40S BF16)

| System (`Unified L1 @ 1024² + 4L Dec` unless noted) | Text Encoder | Total E2E Params | Vis / Txt / E2E ms | COCO mIoU | Neg FP | Pres. F1 | Unseen Agr. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SAM 3 Teacher (`1008²`, `6E/6D`) | Teacher 24L (`353.7M`) | 860.1M (1.0×) | 53.0 / 4.35 / 73.5 | 66.7 | 0.5% | 93.8 | 100.0% |
| Unified Dual-Neck L1 @ `768²` (`τ=0.28`) | Teacher 24L (`353.7M`) | 430.4M (2.0×) | 5.8 / 4.35 / **22.9** | 59.0 | 1.9% | 90.9 | 62.6% (64.3%@0.35) |
| Unified Dual-Neck L1 @ `1024²` (`τ=0.35` / `0.28`) | Teacher 24L (`353.7M`) | 430.4M (2.0×) | 8.5 / 4.35 / 26.6 | 58.9 / 59.3 | **1.5%** / 1.9% | 90.1 / 91.0 | **67.4%** / 65.1% |
| **Unified `1024²` + `SVD256-4L`** | **Frozen SVD (`63.6M`)** | **140.3M (6.1×)** | 8.5 / 0.80 / — | 59.3 / 59.3 | **1.5% / 1.6%** | 90.3 / 91.3 | 60.2% / 60.4% |
| **Unified `1024²` + `SVD192-2L`** | **Frozen SVD (`35.2M`)** | **111.9M (7.7×)** | 8.5 / **0.44** / — | **59.3 / 59.4** | 1.6% / **1.6%** | 90.3 / **91.4** | 55.6% / 54.4% |
| **Unified `1024²` + `OpenCLIP ViT-B/32`** | **OpenCLIP+MLP (`63.7M`)** | **140.4M (6.1×)** | 8.5 / 2.57 / — | 59.0 / **59.3** | **1.5% / 1.6%** | 90.1 / 91.3 | **61.2% / 61.7%** |

- **Batched Multi-Concept Scaling (L40S BF16, `N=32`):** Batching text prompts over a shared `72×72` FPN cache with bit-exact presence gating reaches **`151.6` concepts/s (`6.59 ms`/concept)** at `768²` and **`149.8` concepts/s (`6.68 ms`/concept)** at `1024²` (`25%` hit rate) and `132.8` concepts/s at `50%` hit rate—**`11.1×` faster** than single-prompt SAM 3 (`13.6` concepts/s) and **`1.8×` faster** than `N=32` batched SAM 3 (`84.9` concepts/s).

---

## Repository Structure

```text
.
├── report.tex / report.pdf             # Final research report (NeurIPS 2025 format)
├── poster.tex / poster.pdf             # 36×24 in landscape academic research poster
├── main.tex / main.pdf                 # Original project proposal
├── references.bib / neurips_2025.sty   # LaTeX bibliography & style
├── src/
│   ├── models_wrapper.py               # SAM 3 & EfficientViT-SAM wrappers
│   ├── text_grounding_student.py       # FastGroundingFPNNeck & FrozenGroundingHead wrappers
│   ├── datasets_zip.py                 # Zero-extraction COCO & HQSeg-44K zip loaders
│   ├── metrics.py                      # IoU, Boundary IoU (BIoU), interactive clicker
│   ├── cache_sam3_features.py          # Offline FP16 SAM 3 interactive feature caching
│   ├── cache_sam3_grounding_fpn2.py    # Offline FP16 SAM 3 72×72 grounding fpn[2] caching
│   ├── train_feature_kd.py             # Stage 1 (L0/L1 interactive) feature alignment
│   ├── train_stage3_dereg.py           # Stage 2 confidence-filtered soft-logit + 128² crop + 3-click KD
│   ├── train_unified_dualneck_step1.py # Stage 1+2 unified dual-neck L1 training (768²/1024²)
│   ├── train_text_v2_frozen_head_step2.py  # Stage 2 frozen-head grounding neck calibration
│   ├── train_distill_text_encoder.py   # 120K-phrase text-encoder KD (SVD192/256, OpenCLIP)
│   ├── train_distill_encoder_3l.py     # Cross-modal encoder 6L->3L distillation ablation
│   ├── eval_suite.py                   # Zero-shot COCO (ViTDet AP, 1/3-click) & HQSeg-44K eval
│   ├── eval_crop_zoom_3click.py        # Zero-retraining selective crop-and-zoom COCO evaluation
│   ├── eval_sam3_text_v2.py            # Zero-shot COCO + 20-phrase unseen text-grounding eval
│   ├── eval_dec4l_500.py               # 4-layer decoder early-exit & calibration evaluation
│   ├── bench_exact_head_optimizations.py   # Stage profiling & bit-exact presence gating
│   ├── bench_batched_multiconcept.py   # N=1..32 batched multi-concept scaling benchmark
│   ├── bench_h100_speed.py             # H100 interactive latency & throughput benchmark
│   ├── generate_single_purpose_plots_cpu.py    # Quantitative STIX-serif PDF figure generation
│   └── generate_single_purpose_visuals_gpu.py  # Qualitative & PCA PDF figure generation
├── cluster_scripts/                    # MIT ORCD Slurm (.sbatch) scripts
└── results/
    ├── EXPERIMENT_NOTES.md             # Experiment notes & checkpoint mapping
    ├── eval_*.json / bench_*.json      # Complete zero-shot & systems JSON logs
    └── academic_figs/                  # Publication-grade vector PDF figures
```

---

## Reproducing Builds & Figures

```bash
# Regenerate quantitative STIX-serif PDF figures from results/eval_*.json
python3 src/generate_single_purpose_plots_cpu.py

# Compile the final report (NeurIPS 2025)
pdflatex report.tex && bibtex report && pdflatex report.tex && pdflatex report.tex

# Compile the 36x24 conference poster
pdflatex poster.tex && pdflatex poster.tex
```

> **Note:** Model checkpoints (`.pt` / `.pth`) and dataset archives are excluded via `.gitignore` due to size. See [results/EXPERIMENT_NOTES.md](results/EXPERIMENT_NOTES.md) and `cluster_scripts/` for full Slurm training and evaluation scripts.
