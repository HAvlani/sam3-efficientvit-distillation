# Distilling SAM 3 Without Concept Labels: Unified Multi-Prompt Segmentation via a Frozen Cross-Modal Interface

**Authors:** Nicole Lipschitz, Arjun Melwani, Harshil Avlani (MIT)

We study whether a single compact model (`105.5M` active parameters, `8.2×` smaller than `860.1M` SAM 3) can distill both high-resolution geometric prompting (clicks, boxes, exemplars) and open-vocabulary concept segmentation **purely from a frozen SAM 3 teacher** (`160,870` unlabeled images, zero ground-truth mask or proprietary SA-Co concept-label supervision).

---

## Research Question & What This Work Establishes

1. **Teacher Error vs. Student Capacity:** Benchmarking `641.1M` SAM-ViT-H alongside `47.7M` `EfficientViT-SAM-L1` demonstrates that single-click part confusion (`17.4%` vs. `17.0%` IoU) and missed thin structures (`25.2%` vs. `26.2%` BIoU) originate in the SAM 1 teacher rather than compact student capacity.
2. **Interface-Preserving Unification (`0.00%` Drift Across Tasks & Resolutions):** Unlike concurrent SAM 3 compressions requiring proprietary SA-Co supervision (`EfficientSAM3`) or keeping SAM 3's `860M` graph (`Mix-QSAM3`, `SAM3-UNet`), we treat SAM 3's `20.8M` `6E/4D` grounding head as a **frozen cross-modal coordinate system**. Unfreezing the grounding head collapses unseen generalization (`15.4%`), and co-training a shared vision trunk during interactive KD induces `-6.92%` unseen grounding drift despite feature anchoring. Locking the `49.4M` shared pyramid while training a disjoint `6.0M` 4-slot interactive branch and a zero-initialized `0.31M` resolution-conditioned residual adapter achieves `0.00%` drift across `768²` and `1024²` (`54.7% → 57.1%` COCO grounding recovery at `1024²`, exact `0.00 ms` identity at `768²`).
3. **Coupling Grounding and Interactive Decoding in SRAM:** Because interactive skip features (`int_embed`) and grounding FPN maps co-reside in SRAM from one shared `6.74 ms` pass, routing DETR proposals into `MaskDecoder` either *replaces* SAM 3's `2.3M` text `segmentation_head` (`mask_mode="unified_decoder"`, `1.82 ms` faster on L40S at `99.2%–99.9%` mIoU parity) or *refines* boundaries (`mask_mode="synergistic"`, `+0.8` to `+1.3` unseen mIoU across every text tower), while bit-exact presence gating reaches `156.9 concepts/s` (`0.000%` mIoU loss).
4. **Vocabulary Rank vs. Transformer Depth (`5` Towers, `500K` Phrases):** Across `4L` (`22.7M`), `6L` (`29.0M`), `12L-SVD` (`48.0M`), `12L-Raw` (`63.7M`), and `24L` (`353.7M`), `40×` rank-192 SVD token compression is **100% lossless** (`48.0M` `12L-SVD` reaches `62.1%`/`64.0%` unseen vs. `61.8%`/`63.5%` for `63.7M` full-vocab `OpenCLIP`), category grounding holds down to `4L` (`58.2%–58.4%`), and transformer depth alone governs compositional modifier binding (`53.5% → 56.2% → 62.1% → 66.0%`).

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
