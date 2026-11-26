# Distilling SAM 3 into Unified Dual-Modality EfficientViT-SAM

**Authors:** Nicole Lipschitz, Arjun Melwani, Harshil Avlani (MIT)

Pure, zero-heuristic distillation of **SAM 3** (`860.1M` params) into a single compact dual-modality **EfficientViT-SAM** architecture serving both **interactive click/box segmentation** and **open-vocabulary text-prompted concept segmentation** from **one bit-exact shared `38.0M` `EfficientViT-L1` trunk**. Paired with two task-exclusive necks (`5.6M` interactive `SamNeck` and `11.3M` `FastGroundingFPNNeck` → `54.9M` vision total, `8.4×` smaller than SAM 3's `461.8M` vision stack), SAM 3's 100%-frozen grounding head (`24.5M` `6E/6D` or `21.8M` `6E/4D`), and a distilled open-vocabulary text tower (`35.2M`–`63.7M`), our end-to-end unified system spans **`111.9M`–`143.1M` parameters (`6.0×`–`7.7×` smaller than SAM 3)**—complemented by a `34.8M` interactive-only `EfficientViT-SAM-L0` speed variant (`761.6` img/s on H100).

---

## Architecture Overview

1. **Stage 1 — Joint Offline Feature Alignment:** Align the shared `38.0M` `EfficientViT-L1` trunk and both task-exclusive necks on `50K` cached FP16 SAM 3 interactive (`64×64`) and grounding (`72×72` `fpn[2]`) maps (`0.45%` of SA-1B), followed by FP32 BatchNorm recalibration.
2. **Stage 2 — Symmetric Frozen-Trunk Adaptation:** Lock all `38.0M` shared trunk parameters bit-for-bit (`0` modified tensors) and adapt:
   - **Interactive branch (`SamNeck` + `4.1M` decoder):** Pure SAM 3 knowledge distillation trained strictly on SAM 3's argmax teacher predictions and soft boundary logits (`τ=2.0`)—without GT mask fallbacks, GT-oracle candidate selection, `128²` crop losses, or test-time crop-and-zoom heuristics.
   - **Text-grounding branch (`FastGroundingFPNNeck`):** Neck-only calibration through SAM 3's **100%-frozen** grounding head (eliminating open-vocabulary forgetting).
3. **Independent Text-Encoder Distillation:** Distill SAM 3's `353.7M` 24-layer `VETextEncoder` on `120K` leak-free caption phrases (`0` substring overlap with unseen eval prompts) into frozen low-rank SVD transformers (`SVD192-2L` `35.2M`, `SVD256-4L` `63.6M`) or `OpenCLIP ViT-B/32 + MLP` (`63.7M`).
4. **Text Grounding Systems Optimizations:** Evaluated both under an **unmodified `6E/6D` head at default `τ=0.50`** (strict zero-heuristic comparison) and with **4-layer decoder early-exit (`6E/4D`) + threshold calibration (`τ=0.28–0.35`) + bit-exact batched multi-concept presence gating**.

---

## Headline Results

### 1. Interactive Geometric Segmentation (Full-Frame `512²`, Pure SAM 3 KD, H100 FP16)

| Model | Params | H100 Latency | H100 Img/s | COCO AP | GT-Box | COCO 1-pt | COCO Large | COCO 3-pt | HQSeg Box | HQSeg 1-pt | HQSeg 3-pt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SAM 3 (Teacher, `1008²`) | 860.1M | 29.5 ms | 47.9 | **46.9** | **78.7** | **67.1** | 67.6 | **75.0** | **79.5** | 56.4 | **76.0** |
| EfficientViT-SAM-L0 (SAM 1) | 34.8M | 8.8 ms | 761.6 | 45.7 | 79.3 | 55.6 | 62.3 | 73.5 | 78.2 | 57.4 | 80.6 |
| **Ours-L0 (Pure SAM 3 KD)** | **34.8M** | **8.8 ms** | **761.6 (`15.9×`)** | 35.7 | 69.7 | 56.2 (+0.6) | 64.9 | 68.5 | 67.9 | 54.5 | 71.1 |
| EfficientViT-SAM-L1 (SAM 1) | 47.7M | 10.4 ms | 626.6 | 46.2 | 79.6 | 57.0 | 64.2 | 74.3 | 78.9 | **58.1** | **81.3** |
| **Unified Dual-Neck L1 (Pure KD)**† | **47.7M**† | **10.4 ms** | **626.6 (`13.1×`)** | **39.3** | **71.9** | **59.4** (+2.4) | **68.7** | **70.9** | **71.3** | 57.5 | **73.8** |

*†Active interactive pathway inside the `54.9M` unified dual-neck vision stack sharing a bit-exact `38.0M` trunk (`0` mutated tensors) with open-vocab text grounding.*

### 2. Open-Vocabulary Concept Segmentation & End-to-End Compression (500 COCO Val + 600 Unseen Prompts, L40S BF16)

| System (`Unified L1 @ 1024²` unless noted) | Text Encoder | E2E Params | Vis / Txt / E2E ms | COCO mIoU | Neg FP | Pres. F1 | Unseen Agr. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SAM 3 Teacher (`1008²`, `6E/6D`, `τ=0.50`) | Teacher 24L (`353.7M`) | 860.1M (1.0×) | 53.0 / 4.35 / 73.5 | **66.7** | **0.5%** | **93.8** | 100.0% |
| Unified `768²` (`6E/6D`, `τ=0.50`) | Teacher 24L (`353.7M`) | 433.1M (2.0×) | **5.8** / 4.35 / 26.7 | 55.9 | 1.3% | 86.3 | 46.5% |
| Unified `1024²` (`6E/6D`, `τ=0.50`) | Teacher 24L (`353.7M`) | 433.1M (2.0×) | 8.5 / 4.35 / 33.6 | 56.7 | 1.3% | 86.7 | 50.4% |
| **Unified `1024²` + `SVD192-2L` (`6E/6D`, `τ=0.50`)** | Frozen SVD (`35.2M`) | **114.6M (7.5×)** | 8.5 / **0.44** / — | **57.1** | 1.4% | 87.0 | 48.4% |
| **Unified `1024²` + `OpenCLIP B/32` (`6E/6D`, `τ=0.50`)** | OpenCLIP (`63.7M`) | 143.1M (6.0×) | 8.5 / 2.57 / — | 56.6 | **1.2%** | 86.7 | **54.0%** |
| **Unified `768²` + `4L` (`τ=0.28`)** | Teacher 24L (`353.7M`) | 430.4M (2.0×) | **5.8** / 4.35 / **22.9** | 59.0 | 1.9% | 90.9 | 62.6% (`64.3%@0.35`) |
| **Unified `1024²` + `4L` (`τ=0.35 / 0.28`)** | Teacher 24L (`353.7M`) | 430.4M (2.0×) | 8.5 / 4.35 / 26.6 | 58.9 / 59.3 | 1.5% / 1.9% | 90.1 / 91.0 | **67.4%** / 65.1% |
| **Unified `1024²` + `4L` + `SVD192-2L`** | Frozen SVD (`35.2M`) | **111.9M (7.7×)** | 8.5 / **0.44** / — | **59.3 / 59.4** | **1.6%** | **91.4** | 55.6% / 54.4% |
| **Unified `1024²` + `4L` + `OpenCLIP ViT-B/32`** | OpenCLIP (`63.7M`) | **140.4M (6.1×)** | 8.5 / 2.57 / — | 59.0 / 59.3 | **1.5% / 1.6%** | 91.3 | **61.2% / 61.7%** |

- **Grounding Vision Throughput (L40S BF16):** **`132.2 img/s`** (`768²`, **`7.3×`** SAM 3's `18.0 img/s`) and **`87.4 img/s`** (`1024²`, **`4.9×`** SAM 3).
- **Batched Multi-Concept Throughput (`N=32`, presence-gated):** **`151.6 concepts/s`** (`6.59 ms`/concept at `768²`) and **`149.8 concepts/s`** (`1024²`) at `25%` hit rate (`132.8 c/s` at `50%` hit)—**`11.1×` faster** than single-prompt SAM 3 (`13.6 c/s`) and **`1.8×` faster** than `N=32` batched SAM 3 (`84.9 c/s`).

---

## Repository Structure

```text
.
├── report.tex / report.pdf                  # Final research report (NeurIPS 2025 format)
├── poster.tex / poster.pdf                  # 36×24 in landscape academic research poster
├── main.tex / main.pdf                      # Original project proposal
├── references.bib / neurips_2025.sty        # LaTeX bibliography & style
├── src/
│   ├── models_wrapper.py                    # SAM 3 & EfficientViT-SAM wrappers
│   ├── text_grounding_student.py            # FastGroundingFPNNeck & FrozenGroundingHead wrappers
│   ├── datasets_zip.py                      # Zero-extraction COCO & HQSeg-44K zip loaders
│   ├── metrics.py                           # IoU, Boundary IoU (BIoU), interactive clicker
│   ├── cache_sam3_features.py               # Offline FP16 SAM 3 interactive feature caching
│   ├── cache_sam3_grounding_fpn2.py         # Offline FP16 SAM 3 72×72 grounding fpn[2] caching
│   ├── train_feature_kd.py                  # Stage 1 (L0/L1 interactive) feature alignment
│   ├── train_mask_kd.py                     # Stage 2 pure SAM 3 KD (--pure_sam3_argmax, --freeze_backbone_only)
│   ├── train_unified_dualneck_step1.py      # Joint Stage 1 unified dual-neck L1 training (768²/1024²)
│   ├── train_text_v2_frozen_head_step2.py   # Stage 2 frozen-head grounding neck calibration
│   ├── train_distill_text_encoder.py        # 120K-phrase text-encoder KD (SVD192/256, OpenCLIP)
│   ├── train_distill_encoder_3l.py          # Cross-modal encoder 6L->3L distillation ablation
│   ├── eval_suite.py                        # Zero-shot COCO (ViTDet AP, 1/3-click) & HQSeg-44K eval
│   ├── eval_sam3_text_v2.py                 # Zero-shot COCO + 20-phrase unseen text-grounding eval
│   ├── eval_distilled_text_default_t50.py   # Unmodified 6E/6D default tau=0.50 distilled text eval
│   ├── eval_dec4l_500.py                    # 4-layer decoder early-exit & calibration evaluation
│   ├── bench_exact_head_optimizations.py    # Stage profiling & bit-exact presence gating
│   ├── bench_batched_multiconcept.py        # N=1..32 batched multi-concept scaling benchmark
│   ├── bench_h100_speed.py                  # H100 interactive latency & throughput benchmark
│   ├── generate_single_purpose_plots_cpu.py # Quantitative STIX-serif PDF figure generation
│   └── generate_single_purpose_visuals_gpu.py # Qualitative & PCA PDF figure generation
├── cluster_scripts/                         # MIT ORCD Slurm (.sbatch) scripts
└── results/
    ├── EXPERIMENT_NOTES.md                  # Experiment notes & checkpoint mapping
    ├── eval_*.json / bench_*.json           # Complete zero-shot & systems JSON logs
    └── academic_figs/                       # Publication-grade vector PDF figures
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

> **Note:** Model checkpoints (`.pt` / `.pth`) and dataset archives are excluded via `.gitignore` due to size. See `cluster_scripts/` for full ORCD Slurm training and evaluation commands.
