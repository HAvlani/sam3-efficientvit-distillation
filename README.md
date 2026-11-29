# Distilling SAM 3 into Unified EfficientViT-SAM

**Authors:** Nicole Lipschitz, Arjun Melwani, Harshil Avlani (MIT)

Pure-teacher, zero-heuristic distillation of **SAM 3** (`860.1M` params) into **one single-pass `105.5M`-parameter unified model** (`8.2×` smaller active end-to-end than SAM 3; `109.2M` / `7.9×` with unmodified `6E/6D` head) serving clicks, boxes, visual exemplars, and open-vocabulary text from a single `768²` (fast default) or `1024²` (high-detail) forward pass — without proprietary SA-Co/SA-1B end-to-end fine-tuning.

---

## Core Architectural & Scientific Contributions ("Novelty in Natural")

1. **Zero-Shot Bilateral Interface Composition & Scale-Covariant Multi-Res Grounding (`0.00%` Drift):** Unfreezing a shared vision trunk during interactive KD induces `-6.92` unseen grounding drift (`67.6% → 60.7%`) despite feature-anchoring losses. Keeping our aligned `49.36M` vision+grounding pyramid and SAM 3's `6E/4D` grounding head `100%` frozen while training a disjoint `5.95M` 4-slot interactive branch (`1.73M` projections + `4.22M` SAM 3 `PromptEncoder`/`MaskDecoder`) achieves `0.00%` grounding drift, while a zero-initialized `0.31M` scale-covariant residual adapter $F_{\text{grd}}^{(l)}(s) = F_{\text{base}}^{(l)}(s) + (\frac{p_{2,\text{sz}}}{72} - 1)\Delta_l(F_{\text{base}}^{(l)}(s))$ eliminates off-canonical `1024²` grounding degradation (`54.7% → 56.7%` COCO, `0.00 ms` exact no-op at `768²`).
2. **Cross-Head Synergistic & Single-Decoder Grounding (`mask_mode`):** Because interactive `int_embed` (`288²`/`384²`) and grounding FPN maps already co-reside in SRAM from the same forward pass, `predict_text` supports `mask_mode="unified_decoder"` (decoding DETR boxes directly through `MaskDecoder`, running `1.82 ms` *faster* than SAM 3's `segmentation_head` at `99.2%`–`99.9%` mIoU parity) and `mask_mode="synergistic"` (refining DETR masks + boxes through `MaskDecoder`, consistently boosting seen and unseen mIoU/BIoU across all text towers).
3. **Disentangling Vocabulary Matrix Rank from Compositional Transformer Depth (`5` Towers, `500K` Phrases):** Evaluating `4L` (`22.7M`), `6L` (`29.0M`), **`12L-SVD` (`48.0M`)**, `12L-Raw` (`63.7M`), and `24L Teacher` (`353.7M`) proves that rank-192 SVD vocabulary factorization (`40×` smaller token table) is **100% lossless** (`48.0M` `12L-SVD` hits `62.1%`/`64.0%` unseen vs. `61.8%`/`63.5%` for `63.7M` `12L-Raw`), whereas category grounding is depth-invariant down to `4L` (`58.2%`–`58.4%`) and multi-word compositional binding scales monotonically with transformer depth (`53.5% → 56.2% → 62.1% → 66.0%`).
4. **Bit-Exact Presence-Gated Screening & Teacher-vs-Distillation Error Decomposition:** Skipping `segmentation_head` whenever $\sigma(\text{presence}) \le \tau$ accelerates multi-concept screening to `156.9 concepts/s` on L40S at `0.000%` mIoU loss, while benchmarking `641.1M` SAM-ViT-H alongside `47.7M` SAM 1 `L1` proves single-click part confusion and thin-contour loss originate in the SAM 1 teacher rather than compact backbone capacity.

---

## Single-Pyramid Unified Architecture (`105.5M` Active E2E)

| Module | Params | Role |
| :--- | :---: | :--- |
| **Shared Trunk** (`EfficientViT-L1` backbone) | 38.04M | Single multi-resolution (`768²` / `1024²`) squash pass shared across all prompt types |
| **Shared `GroupNorm` Pyramid** (`UnifiedSharedFPNNeck`) | 13.36M | `11.32M` shared/grounding `[fpn0..2]` + `0.31M` zero-init scale-covariant `1024²` grounding adapter + `1.73M` native SAM 3 projections (`sam_hr0/1`, `sam_emb2`) |
| **Interactive Head** (SAM 3 `PromptEncoder` + High-Res `MaskDecoder`) | 4.22M | 4-slot SAM 3 high-res (`288²`/`384²`) mask decoding + iterative `mask_input` refinement (`55.62M` vision+interactive; `7.16 ms` GPU E2E at `768²` on L40S) |
| **Grounding Head** (SAM 3 `6E/4D` Frozen) | 20.84M *(24.53M `6E/6D`)* | 100%-frozen cross-modal transformer + bit-exact presence gating (`+8.22M` live `geometry_encoder` bundled standalone: `113.75M` / `217.82 MB` `BF16`) |
| **Text Encoder** (`OpenCLIP_SVD192_6L` / `12L` Optional) | 29.04M *(47.96M `12L`)* | Rank-192 SVD + trajectory/Stage-B distilled tower (`500K` leak-free LVIS+RefCOCO+COCO phrases; `12.2×` / `7.4×` smaller than `353.7M` teacher) |
| **Total Unified Model (`Ours`)** | **105.5M** *(109.2M `6E/6D`)* | **`8.2×` smaller active end-to-end than SAM 3 (`860.1M`)** |

---

## Standalone Deployment (`UnifiedSAM3Predictor`)

Self-contained native `BF16` checkpoint (`checkpoints/unified_efficientvit_sam3_bf16.pt`, `217.82 MB`, `>=2D` weights in `BF16` + `1D` norms/biases/running stats in `FP32`; verified `0.012%` interactive, `0.007%` text-grounding, and `0.028%` exemplar-box mIoU parity vs. in-memory reference with ZERO dependency on `sam3.pt` or OpenCLIP downloads):

```python
from predictor import UnifiedSAM3Predictor

pred = UnifiedSAM3Predictor.from_pretrained("checkpoints/unified_efficientvit_sam3_bf16.pt", device="cuda", img_size=768)
pred.set_image(rgb_image, compute_grounding=True)  # pass img_size=1024 for high-detail mode
box_mask, iou = pred.predict_box(box_xyxy)         # pixel xyxy across all prompt APIs
click_mask, iou, lr_logits = pred.predict_points(coords, labels, return_logits=True)
refined_mask, iou = pred.predict_points(coords_3pt, labels_3pt, mask_input=lr_logits)
text_results = pred.predict_text(["red double decker bus", "brick wall"], threshold=0.35, mask_mode="synergistic")
```

---

## Zero-Shot Results vs. SAM 3 & SAM-ViT-H (NVIDIA L40S, Zero Heuristics)

### 1. Interactive Geometric Segmentation (COCO 2017 Val & HQSeg-44K)

| Model | E2E / Int. Params | L40S GPU Latency | COCO AP (`AP_S`) | GT-Box | COCO 1-pt (`S / M / L`) | COCO 3-pt *(Refined)* | HQSeg Box | HQSeg 1-pt | HQSeg 3-pt *(Refined)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SAM 3 (Teacher, `1008²`)** | 860.1M / 461.8M | 58.3 ms (`17.2 img/s` B=8) | **46.9** (29.4) | 78.7 | **67.1** (**63.7** / 70.8 / 67.6) | 75.0 | 79.5 | 56.4 | 76.0 |
| **SAM-ViT-H (`1024²`)** | 641.1M / 641.1M | 126.5 ms (`7.2 img/s` E2E) | 46.6 (**30.4**) | 78.3 | 59.0 (57.3 / 61.9 / 57.9) | 73.9 | 73.8 | 53.4 | 79.3 |
| **EfficientViT-SAM-L1 (SAM 1)** | — / 47.7M | 9.6 ms\* (`418.6 img/s` B=16) | 46.2 (28.7) | **79.6** | 57.0 (49.4 / 60.8 / 64.2) | 74.3 | 78.9 | 58.1 | 81.3 |
| **Ours (`768²` Default)** | **105.5M / 55.6M** | **7.16 ms** (`121.4 img/s` B=8) | 43.6 (25.1) | 76.1 | 64.8 (56.2 / 70.7 / **70.9**) | 74.9 *(78.0)* | 78.1 | **62.5** | 78.7 *(83.5)* |
| **Ours (`1024²` Multi-Res)** | **105.5M / 55.6M** | 14.0 ms (`50.2 img/s` B=8) | **44.5** (**26.8**) | **77.0** | **66.2** (**59.3** / **71.4** / 70.6) | **75.4 *(78.7)*** | **79.6** | 62.4 | **79.8 *(84.9)*** |

\*`9.62 ms` predictor E2E (`3.59 ms` GPU vision) for `L1`; `Ours` (`768²`) measures `7.16 ms` pipelined interactive GPU E2E (`6.32 ms` vision + `1.93 ms` high-res decoder; `8.1×` faster than SAM 3 and `17.7×` faster than SAM-ViT-H). At `1024²`, `Ours` retains **`98.7%` of `860.1M` SAM 3's COCO 1-Click (`66.2%` vs. `67.1%`; `+9.2` over `L1` and `+7.2` over SAM-ViT-H)**, beats SAM 3 on Medium/Large COCO 1-Click and 3-Click (`75.4%` stateless / `78.7%` `mask_input` refined), and surpasses both SAM 3 and SAM-ViT-H across all HQSeg-44K metrics (`79.6%` Box, `62.4%` 1-Click, `84.9%` refined 3-Click).

### 2. Open-Vocabulary Grounding, Rank-vs-Depth Scaling & Cross-Head Synergy (`768²`, L40S `BF16`)

| Configuration (`500` COCO Val + `600` Unseen Prompts) | Active E2E | L40S Vis Thr. | Cached E2E Latency | COCO mIoU | Neg FP | Pres. F1 | Unseen mIoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SAM 3 Teacher (`24L` Text `353.7M`, `6E/6D`, `τ=0.50`) | 860.1M (`1.0×`) | `17.2 img/s` | `75.5 ms` (`141.7 c/s` `N=32`) | **66.7** | **0.5%** | **93.8** | 100.0% *(ref)* |
| Ours (`SVD192-6L`, Unmodified `6E/6D`, `τ=0.50`) | 109.2M (`7.9×`) | **`132.4 img/s` (`7.7×`)** | `26.7 ms` | 56.4 | **1.9%** | 87.3 | 51.2% |
| **Ours (`SVD192-6L` `29.0M`, `6E/4D`, `τ=0.35`, DETR / Synergistic)** | **105.5M (`8.2×`)** | **`132.4 img/s` (`7.7×`)** | **`23.1 / 25.4 ms` (`156.9 c/s` `N=32`)** | **58.4 / 58.6** | 3.0% | 90.4 | **56.2% / 57.0%** |
| **Ours (`SVD192-12L` `48.0M`, `6E/4D`, `τ=0.35`, DETR / Synergistic)** | 123.9M (`6.9×`) | **`132.4 img/s` (`7.7×`)** | `23.1 / 25.4 ms` | 58.3 / 58.4 | **2.7%** | **90.5** | **62.1% / 63.1%** *(64.0% `τ=0.28`)* |
| Ours (`SVD192-4L` `22.7M`, `6E/4D`, `τ=0.35`) | **98.7M (`8.7×`)** | **`132.4 img/s` (`7.7×`)** | **`23.1 ms`** | 58.4 | 2.8% | 90.1 | 53.5% |

---

## Reproducing Figures & Builds

```bash
# Regenerate quantitative STIX-serif PDF/PNG figures from results/*.json
python3 src/generate_single_purpose_plots_cpu.py

# Compile final report (NeurIPS 2025) and 36x24 conference poster
pdflatex report.tex && bibtex report && pdflatex report.tex && pdflatex report.tex
pdflatex poster.tex && pdflatex poster.tex
```

> **Note:** Checkpoints and raw dataset archives are excluded via `.gitignore`; active training/evaluation/benchmark scripts live in `src/`, ORCD Slurm scripts in `cluster_scripts/`, and earlier experimental iterations in `archive/`.
