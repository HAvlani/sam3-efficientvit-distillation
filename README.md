# Distilling SAM 3 into Unified EfficientViT-SAM

**Authors:** Nicole Lipschitz, Arjun Melwani, Harshil Avlani (MIT)

Clean, zero-heuristic distillation of **SAM 3** (`860.1M` params) into **one single `144.4M`-parameter unified model** (`6.0×` smaller end-to-end) that preserves SAM 3's full geometric interactive segmentation (clicks/boxes) and open-vocabulary text-prompted concept segmentation.

---

## Unified Architecture (`144.4M` E2E Parameters)

| Module | Params | Role |
| :--- | :---: | :--- |
| **Shared Trunk** (`EfficientViT-L1` backbone) | 38.0M | Shared across both modalities (locked bit-for-bit after Stage 1) |
| **Interactive Branch** (`SamNeck` + Prompt/Mask Decoder) | 9.6M *(5.6M + 4.1M)* | `512²` full-frame click/box segmentation (`626.6 img/s` H100, `13.1×` SAM 3) |
| **Grounding Neck** (`FastGroundingFPNNeck`, `768²`) | 11.3M | Native `72×72` `GroupNorm` neck (`132.2 img/s` L40S, `7.3×` SAM 3) |
| **Grounding Head** (SAM 3 `6E/4D` Frozen) | 21.8M *(24.5M `6E/6D`)* | 100%-frozen cross-modal transformer + bit-exact presence gating |
| **Text Encoder** (`OpenCLIP ViT-B/32 + MLP`) | 63.7M | Distilled on `120K` leak-free caption phrases (`3.4×` faster batched `N=32`) |
| **Total Unified Model (`Ours`)** | **144.4M** *(147.1M `6E/6D`)* | **`6.0×` smaller than SAM 3 (`860.1M`)** |

**Training Pipeline (Zero Heuristics):**
1. **Stage 1 — Joint Offline Feature Alignment:** Align the shared `38.0M` trunk and both necks against `50K` cached FP16 SAM 3 interactive (`64×64`) and grounding (`72×72`) feature maps (`0.45%` of SA-1B), followed by FP32 BatchNorm recalibration.
2. **Stage 2 — Symmetric Frozen-Trunk Adaptation:** Lock all `38.0M` trunk weights bit-for-bit (`0` modified tensors), train `SamNeck` + interactive decoder on pure SAM 3 argmax predictions and soft logits (`τ=2.0`, zero GT fallback or crop heuristics), calibrate `FastGroundingFPNNeck` through SAM 3's 100%-frozen grounding head, and distill `OpenCLIP ViT-B/32` independently on `120K` leak-free phrases.

---

## Zero-Shot Results vs. SAM 3

### 1. Interactive Geometric Segmentation (Full-Frame `512²`, Pure SAM 3 KD, H100 FP16)

| Model | E2E / Int. Params | H100 Latency | H100 Img/s | COCO AP | GT-Box | COCO 1-pt | COCO Large | COCO 3-pt | HQSeg Box | HQSeg 1-pt | HQSeg 3-pt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SAM 3 (Teacher, `1008²`) | 860.1M / 466.0M | 29.5 ms | 47.9 | **46.9** | 78.7 | **67.1** | 67.6 | **75.0** | **79.5** | 56.4 | 76.0 |
| EfficientViT-SAM-L1 (SAM 1) | — / 47.7M | 10.4 ms | 626.6 | 46.2 | **79.6** | 57.0 | 64.2 | 74.3 | 78.9 | **58.1** | **81.3** |
| **Ours (`144.4M` Unified)** | **144.4M / 47.7M** | **10.4 ms** | **626.6 (`13.1×`)** | 39.3 | 71.9 | **59.4** *(+2.4)* | **68.7** | 70.9 | 71.3 | 57.5 | 73.8 |

### 2. Open-Vocabulary Concept Segmentation (500 COCO Val + 600 Unseen Prompts, L40S BF16)

| Model | E2E Params | Vis Thr. (L40S) | E2E Latency (`N=1` cached) | COCO mIoU | Neg FP | Pres. F1 | Unseen Agr. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SAM 3 Teacher (`6E/6D`, `τ=0.50`) | 860.1M (`1.0×`) | `18.0 img/s` | `73.5 ms` (`13.6 c/s`) | **66.7** | **0.5%** | **93.8** | 100.0% *(ref)* |
| Ours (Unmodified `6E/6D`, `τ=0.50`) | 147.1M (`5.8×`) | **`132.2 img/s` (`7.3×`)** | `26.7 ms` | 56.2 *(84.3%)* | **1.4%** | 86.4 | 53.7% |
| **Ours (`6E/4D`, `τ=0.35 / 0.28`)** | **144.4M (`6.0×`)** | **`132.2 img/s` (`7.3×`)** | **`22.9 ms` (`151.6 c/s` `N=32`)** | **58.6 / 58.8** *(88.2%)* | 1.8% / 2.2% | 89.4 / **90.7** | **61.5% / 60.1%** |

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
