# Distilling SAM 3 into Unified EfficientViT-SAM

**Authors:** Nicole Lipschitz, Arjun Melwani, Harshil Avlani (MIT)

Clean, zero-heuristic distillation of **SAM 3** (`860.1M` params) into **one single-pass `108.2M`-parameter unified model** (`8.0×` smaller end-to-end; `110.9M` / `7.8×` with unmodified `6E/6D` head) that preserves SAM 3's full geometric interactive segmentation (clicks/boxes) and open-vocabulary text-prompted concept segmentation.

---

## Single-Pass Unified Architecture (`108.2M` E2E Parameters)

| Module | Params | Role |
| :--- | :---: | :--- |
| **Shared Trunk** (`EfficientViT-L1` backbone) | 38.0M | Single `768²` squash pass shared across both modalities (locked after Stage 1) |
| **Shared `GroupNorm` Neck** (`UnifiedSharedFPNNeck` + `SafeLN2d`) | 15.2M | Shared `72²` core (`0.34M`) branching to `64²` interactive adapter w/ stride-3 `s1`+`s2` skips (`3.91M`) & `[288², 144², 72²]` grounding FPN (`10.97M`) |
| **Interactive Decoder** (SAM 1 prompt+mask) | 4.1M | Linear squash coordinate decoding (`46.4M` active interactive path; `6.09 ms` GPU E2E on L40S) |
| **Grounding Head** (SAM 3 `6E/4D` Frozen) | 21.8M *(24.5M `6E/6D`)* | 100%-frozen cross-modal transformer + bit-exact batched presence gating |
| **Text Encoder** (`OpenCLIP_SVD192_6L` + MLP) | 29.0M | 6-layer rank-192 SVD-compressed tower distilled on `120K` clean phrases (`1.26 ms` total for `N=32`, `12.2×` smaller) |
| **Total Unified Model (`Ours`)** | **108.2M** *(110.9M `6E/6D`)* | **`8.0×` smaller than SAM 3 (`860.1M`)** |

**Training Pipeline (Zero Heuristics):**
1. **Stage 1 — Single-Pass Shared-Neck Feature Alignment (`6` Epochs):** Align `EfficientViT-L1` + `UnifiedSharedFPNNeck` against `50K` cached exact `768²` squash FP16 SAM 3 interactive (`64×64`) and grounding (`72×72`) feature maps with channel `LN-MSE`, spatial gradient $L_1$, and cosine loss (`val_int_ln = 0.226`, `val_grd_ln = 0.274`), followed by FP32 BatchNorm recalibration and `400` online `fpn[0]/fpn[1]` steps.
2. **Stage 2 — Orthogonal Parallel Frozen-Trunk Adaptation (`0` Mutated Shared Tensors):** Lock the `38.04M` trunk + `0.34M` `lat_s2/3/4` bit-for-bit (`0` edited tensors). In parallel: **(2A)** pre-warm high-res `stage1/stage2` interactive skips (`600` offline steps) and run `10,000` online steps of Pure SAM 3 argmax KD (`τ=2.0`, `λ_kd=0.25`, `λ_feat=1.5`, zero GT fallback or crop heuristics); **(2B)** calibrate the `10.97M` grounding neck branch (`6K` images × `2` epochs, `lr=4e-5`) through SAM 3's 100%-frozen grounding head; and **(2C)** distill SAM 3's `353.7M` text tower independently into `29.0M` `OpenCLIP_SVD192_6L` over `120K` leak-free phrases.

---

## Zero-Shot Results vs. SAM 3 (NVIDIA L40S, Zero Heuristics)

### 1. Interactive Geometric Segmentation (`768²` Single-Pass Squash, Pure SAM 3 KD)

| Model | E2E / Active Int. Params | L40S GPU E2E (B=16 Vision) | COCO AP | GT-Box | COCO 1-pt | COCO Large | COCO 3-pt | HQSeg Box | HQSeg 1-pt | HQSeg 3-pt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SAM 3 (Teacher, `1008²`) | 860.1M / 466.0M | 59.1 ms *(17.0 img/s B=8)* | **46.9** | 78.7 | **67.1** | 67.6 | **75.0** | 79.5 | 56.4 | 76.0 |
| EfficientViT-SAM-L1 (SAM 1) | — / 47.7M | 9.6 ms* *(417.6 img/s)* | 46.2 | **79.6** | 57.0 | 64.2 | 74.3 | 78.9 | 58.1 | **81.3** |
| **Ours (`108.2M` Single-Pass)** | **108.2M / 46.4M** | **6.1 ms** *(187.4 img/s)* | 38.8 | 70.3 | **60.1** *(+3.2)* | **70.7** | 70.2 | **79.8** | **61.8** | 78.9 |

\*`9.62 ms` predictor E2E for `L1` vs. `12.37 ms` predictor / `6.09 ms` GPU E2E for `Ours` on L40S (`9.7×` GPU E2E speedup and `11.0×` `B=16` vs. `B=8` vision throughput over SAM 3).

### 2. Open-Vocabulary Concept Segmentation (`500` COCO Val + `600` Unseen Prompts, L40S BF16)

| Model | E2E Params | Vis Thr. (L40S) | E2E Latency (`N=1` cached) | COCO mIoU | Neg FP | Pres. F1 | Unseen Agr. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SAM 3 Teacher (`6E/6D`, `τ=0.50`) | 860.1M (`1.0×`) | `17.0 img/s` | `76.1 ms` (`13.1 c/s`) | **66.7** | **0.5%** | **93.8** | 100.0% *(ref)* |
| Ours (Unmodified `6E/6D`, `τ=0.50`) | 110.9M (`7.8×`) | **`132.2 img/s` (`7.8×`)** | `26.6 ms` | 56.2 *(84.3%)* | **1.8%** | 87.2 | 52.0% |
| **Ours (`6E/4D`, `τ=0.35 / 0.28`)** | **108.2M (`8.0×`)** | **`132.2 img/s` (`7.8×`)** | **`23.0 ms` (`156.6 c/s` `N=32`)** | **58.2 / 58.2** *(87.3%)* | 2.8% / 3.4% | 90.2 / **91.1** | **53.3% / 53.9%** |

---

## Reproducing Figures & Builds

```bash
# Regenerate quantitative STIX-serif PDF figures from results/eval_*.json
python3 src/generate_single_purpose_plots_cpu.py

# Compile final report (NeurIPS 2025) and 36x24 conference poster
pdflatex report.tex && bibtex report && pdflatex report.tex && pdflatex report.tex
pdflatex poster.tex && pdflatex poster.tex
```

> **Note:** Checkpoints and raw dataset archives are excluded via `.gitignore`; all training/evaluation scripts live in `src/` and ORCD Slurm scripts in `cluster_scripts/`.
