# Distilling SAM 3 into Unified EfficientViT-SAM

**Authors:** Nicole Lipschitz, Arjun Melwani, Harshil Avlani (MIT)

Clean, zero-heuristic distillation of **SAM 3** (`860.1M` params) into **one single-pass `106.1M`-parameter unified model** (`8.1×` smaller active end-to-end than SAM 3; `108.9M` / `7.9×` with unmodified `6E/6D` head) serving both geometric interactive segmentation (clicks/boxes) and open-vocabulary text-prompted concept segmentation from a single `768²` (fast default) or `1024²` (high-detail) forward pass.

---

## Single-Pyramid Pure-SAM3 Architecture (`106.1M` Active E2E)

| Module | Params | Role |
| :--- | :---: | :--- |
| **Shared Trunk** (`EfficientViT-L1` backbone) | 38.04M | Single multi-resolution (`768²` / `1024²`) squash pass shared across both tasks |
| **Shared `GroupNorm` Pyramid** (`UnifiedSharedFPNNeck`) | 13.05M | Shared `[288², 144², 72²]` pyramid: `11.32M` shared/grounding `[fpn0, fpn1, fpn2]` + `1.73M` native SAM 3 projections (`sam_hr0` `[32ch, 288²]`, `sam_hr1` `[64ch, 144²]`, `sam_emb2` `[256ch, 72²]`) |
| **Interactive Head** (SAM 3 `PromptEncoder` + High-Res `MaskDecoder`) | 4.22M | Native SAM 3 high-resolution (`288²` / `384²`) mask decoding directly from the shared pyramid (`55.31M` vision+interactive; `7.15 ms` GPU E2E at `768²` on L40S) |
| **Grounding Head** (SAM 3 `6E/4D` Frozen) | 21.8M *(24.5M `6E/6D`)* | 100%-frozen cross-modal transformer + bit-exact batched presence gating (`+8.2M` optional `geometry_encoder` when bundled standalone: `113.4M` / `216.7 MB` `FP16` weights) |
| **Text Encoder** (`OpenCLIP_SVD192_6L` + MLP) | 29.04M | 6-layer rank-192 SVD-compressed tower distilled on `500K` leak-free phrases (`12.2×` smaller than SAM 3's `353.7M` tower) |
| **Total Unified Model (`Ours`)** | **106.1M** *(108.9M `6E/6D`)* | **`8.1×` smaller than SAM 3 (`860.1M`)** |

**Training Pipeline (Zero Heuristics):**
1. **Shared-Pyramid Initialization & Alignment:** Align `EfficientViT-L1` + `[288², 144², 72²]` `GroupNorm` pyramid on `50K` cached SAM 3 embeddings (`val_int_ln = 0.226`, `val_grd_ln = 0.274`), calibrate the frozen-head `11.32M` grounding FPN (`6K` images, zero mutations to trunk/`lat_s2/3/4`), and distill `29.04M` `OpenCLIP_SVD192_6L` independently over `500,000` leak-free caption phrases (`0` overlap with unseen evaluation phrases).
2. **Two-Phase Pure-SAM3 Interactive Distillation (`160,870` Images, `{768² 75%, 1024² 25%}`):** Lock the `38.04M` trunk and `11.32M` shared/grounding pyramid bit-for-bit (`0` mutated frozen tensors). Phase 1 (`2,500` steps) aligns `sam_hr0/1` + `sam_emb2` (`1.73M`) against online SAM 3 `high_res_feats` and `image_embed` with `PromptEncoder`/`MaskDecoder` frozen; Phase 2 (`5,500` steps) jointly distills `1.73M` projections + `4.22M` SAM 3 high-res interactive heads (`5.95M` total trainable) over balanced COCO+HQSeg prompts with pure SAM 3 argmax logit/IoU KD (`τ=2.0`, zero GT fallback heuristics) + 3-level online feature anchoring.

---

## Standalone Deployment (`UnifiedSAM3Predictor`)

Exported self-contained checkpoint: `checkpoints/unified_efficientvit_sam3_fp16.pt` (`216.67 MB`, `FP16` weights run under `BF16` inference autocast, `113.43M` total weights including `8.17M` optional `geometry_encoder`; verified `0.05` interactive and `0.62` grounding mIoU parity vs.\ in-memory reference with ZERO dependency on `sam3.pt` or OpenCLIP weight downloads):

```python
from predictor import UnifiedSAM3Predictor

pred = UnifiedSAM3Predictor.from_pretrained("checkpoints/unified_efficientvit_sam3_fp16.pt", device="cuda", img_size=768)
pred.set_image(rgb_image, compute_grounding=True)  # pass img_size=1024 for high-detail mode
box_mask, iou = pred.predict_box(box_xyxy)
click_mask, iou = pred.predict_points(coords, labels)
text_results = pred.predict_text(["red double decker bus", "brick wall"], threshold=0.35)
```

---

## Zero-Shot Results vs. SAM 3 & SAM-ViT-H (NVIDIA L40S, Zero Heuristics)

### 1. Interactive Geometric Segmentation (COCO 2017 Val & HQSeg-44K)

| Model | E2E / Int. Params | L40S GPU Latency | COCO AP (`AP_S`) | GT-Box | COCO 1-pt (`S / M / L`) | COCO 3-pt | HQSeg Box | HQSeg 1-pt | HQSeg 3-pt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SAM 3 (Teacher, `1008²`)** | 860.1M / 466.0M | 58.9 ms (`17.1 img/s` B=8) | **46.9** (29.4) | 78.7 | **67.1** (63.7 / 70.8 / 67.6) | **75.0** | 79.5 | 56.4 | 76.0 |
| **SAM-ViT-H (`1024²`)** | 641.1M / 641.1M | 126.5 ms (`7.2 img/s` E2E) | 46.6 (**30.4**) | 78.3 | 59.0 (57.3 / 61.9 / 57.9) | 73.9 | 73.8 | 53.4 | 79.3 |
| **EfficientViT-SAM-L1 (SAM 1)** | — / 47.7M | 9.7 ms\* (`413.5 img/s` B=16) | 46.2 (28.7) | **79.6** | 57.0 (49.4 / 60.8 / 64.2) | 74.3 | 78.9 | 58.1 | **81.3** |
| **Ours (`768²` Default)** | **106.1M / 55.3M** | **7.15 ms** (`121.2 img/s` B=8) | 38.0 (19.6) | 69.2 | 56.4 (47.4 / 59.2 / **67.5**) | 69.8 | 78.8 | 65.1 | 78.4 |
| **Ours (`1024²` Multi-Res)** | **106.1M / 55.3M** | 13.8 ms (`62.6 img/s` B=8) | 38.3 (**21.3**) | 70.3 | **60.7** (**54.4** / **64.1** / 66.4) | **71.1** | **80.0** | **66.0** | **79.7** |

\*`9.70 ms` predictor E2E (`3.62 ms` GPU vision) for `L1`; `Ours` (`768²`) measures `7.15 ms` pipelined interactive GPU E2E (`6.33 ms` interactive vision + `1.82 ms` SAM 3 high-res decoder; `14.74 ms` predictor E2E, `8.2×` GPU speedup vs. SAM 3 and `17.7×` vs. SAM-ViT-H). At `1024²` (same weights, zero retraining), `Ours` beats both SAM 3 and SAM-ViT-H across all three HQSeg-44K metrics (`+9.6` / `+12.5` HQ 1-Click) and improves COCO Small 1-Click by `+7.1` points (`54.4%` vs. `49.4%` SAM 1 `L1`).

### 2. Open-Vocabulary Concept Segmentation (`500` COCO Val + `600` Unseen Prompts, L40S `BF16`)

| Model | E2E Params | Vis Thr. (L40S `768²`) | E2E Latency (`N=1` cached) | COCO mIoU | Neg FP | Pres. F1 | Unseen Agr. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SAM 3 Teacher (`6E/6D`, `τ=0.50`) | 860.1M (`1.0×`) | `17.0 img/s` | `76.1 ms` (`13.1 c/s`) | **66.7** | **0.5%** | **93.8** | 100.0% *(ref)* |
| Ours (`OpenCLIP_SVD192_6L`, Unmodified `6E/6D`, `τ=0.50`) | 108.9M (`7.9×`) | **`132.2 img/s` (`7.8×`)** | `26.8 ms` | 57.0 *(85.5%)* | **2.3%** | 87.9 | 52.3% |
| **Ours (`6E/4D`, `τ=0.35 / 0.28`)** | **106.1M (`8.1×`)** | **`132.2 img/s` (`7.8×`)** | **`23.2 ms` (`156.9 c/s` `N=32`)** | **58.6 / 58.6** *(87.9%)* | 2.8% / 3.4% | 90.6 / **91.1** | **53.9% / 53.3%** |

---

## Reproducing Figures & Builds

```bash
# Regenerate quantitative STIX-serif PDF/PNG figures from results/*.json
python3 src/generate_single_purpose_plots_cpu.py

# Compile final report (NeurIPS 2025) and 36x24 conference poster
pdflatex report.tex && bibtex report && pdflatex report.tex && pdflatex report.tex
pdflatex poster.tex && pdflatex poster.tex
```

> **Note:** Checkpoints and raw dataset archives are excluded via `.gitignore`; all training/evaluation scripts live in `src/` and ORCD Slurm scripts in `cluster_scripts/`.
