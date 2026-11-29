# Distilling SAM 3 Without Concept Labels: Single-Pass Multi-Prompt Unification via a Frozen Cross-Modal Interface

**Authors:** Nicole Lipschitz, Arjun Melwani, Harshil Avlani (MIT)

We study whether a single compact model at one canonical `768²` resolution (`108.9M` text-active / `117.1M` 4-modality bundled parameters, `7.9× / 7.3×` smaller than `860.1M` SAM 3) can inherit SAM 3's four prompt modalities—**spatial clicks, bounding boxes, open-vocabulary text, and visual exemplars**—**purely from a frozen SAM 3 teacher** (`160,870` unlabeled images, zero ground-truth mask labels, zero proprietary SA-Co concept annotations, and zero auxiliary resolution adapters or ensemble heuristics).

---

## Research Question & What This Work Establishes

1. **Teacher Error vs. Naive SAM 1-Student Collapse:** Benchmarking `641.1M` SAM-ViT-H alongside `47.7M` `EfficientViT-SAM-L1` shows that single-click part confusion (`17.4%` vs. `17.0%` IoU) and blurred thin boundaries (`25.2%` vs. `26.2%` BIoU) originate in the SAM 1 teacher itself. However, naively swapping SAM 1 for SAM 3 inside an unchanged `EfficientViT-SAM-L1` (`512²`, skip-free `64×64` decoder) lifts Large 1-click `+10.6` (`64.2% → 74.8%`) and HQSeg 1-click `+8.3` (`58.1% → 66.4%`) **yet crashes COCO ViTDet Box AP from `46.2 → 37.4` (`AP_S: 28.7 → 18.0`)** while discarding text and visual-exemplar grounding.
2. **Single-Pass Frozen-Interface Unification (`0.00%` Drift Across All 4 Modalities):** Unlike concurrent SAM 3 compressions requiring supervised SA-Co fine-tuning (`EfficientSAM3`), replacing SAM 3's detector (`EOVSAM`), or retaining SAM 3's `860M` graph (`Mix-QSAM3`, `SAM3-UNet`), we treat SAM 3's intact `6E/6D` grounding transformer (`24.53M`) and `geometry_encoder` (`8.22M`) as a **frozen cross-modal coordinate system**. Unfreezing the grounding head collapses unseen generalization (`15.4%`), unfrozen trunk co-training causes `-6.92%` unseen grounding drift, and task-specific trunk LoRA breaks single-pass sharing. Locking our aligned `49.36M` `[288², 144², 72²]` pyramid and distilling a disjoint `5.95M` pure-`u_T` 4-slot interactive branch achieves `0.00%` drift in one `7.10 ms` shared pass—recovering `43.5` COCO AP (`+7.6` `AP_S` over naive KD), running `6.4×` faster interactively (`9.07 ms` vs. `58.3 ms`), **surpassing `860M` SAM 3 on HQSeg-44K 1-click by `+10.1` mIoU (`66.5%` vs. `56.4%`)**, and transferring zero-shot to 1-box multi-instance visual-exemplar discovery (`65.6%` union mIoU, `15.1%` non-seed discovery vs. `0.0%` for box-only segmenters).
3. **Exact Vision-Stride Attribution:** Evaluating SAM 3's uncompressed `353.7M` text encoder directly atop our `768²` pyramid proves that small-concept grounding (`26.1%` `mIoU_S` vs. `25.8%` with our `29.0M` `6L` text student) and `7×7` `roi_align` non-seed exemplar discovery are **100% vision-stride-bound**, with zero category-level loss from `12.2×` text compression (`56.5% / 57.9%` vs. `56.1% / 58.1%` COCO mIoU).
4. **Three-Axis Text Scaling Law (`9` Towers, `500K` Clean Phrases, Image-Free):** Pure 1-stage image-free token alignment outperforms 2-stage hidden-trajectory + image calibration by `+3.4` to `+4.5` unseen mIoU (`60.3% / 64.4%` vs. `57.0% / 59.8%`). Across SVD rank `r ∈ {64, 128, 192, 512}`, depth `{4L, 6L, 12L, 24L}`, and weight-shared looped `6L×2` (`12` sequential passes at `29.0M` params), category nouns hold flat down to `r=64` (`7.9×` smaller vs. `OpenCLIP`, `15.9×` vs. SAM 3) and `4L` (`22.7M`), rank-`192` SVD (`2.64×` vs. `OpenCLIP`, `5.28×` vs. SAM 3) is completely lossless (`66.4%` vs. `65.1%` full-vocab `12L`), and **weight-shared `Looped 6L×2` (`63.7%`) proves compositional modifier binding requires distinct higher-layer parameters rather than recurrent attention hops**.

---

## Single-Resolution (`768²`) Unified Architecture

| Module | Params | Role |
| :--- | :---: | :--- |
| **Shared Trunk** (`EfficientViT-L1` backbone) | 38.04M | Canonical `768²` unpadded squash pass shared across all 4 prompt modalities |
| **Shared `GroupNorm` Pyramid** (`UnifiedSharedFPNNeck`) | 13.05M | `11.32M` locked `[288², 144², 72²]` shared/grounding FPN + `1.73M` interactive projections (`sam_hr0/1`, `sam_emb2`; `0` scale adapters) |
| **Interactive Head** (SAM 3 `PromptEncoder` + High-Res `MaskDecoder`) | 4.22M | Pure-`u_T` 4-slot high-res (`288²`) mask decoding + stateful `mask_input` refinement (`55.31M` vision+interactive; `9.07 ms` GPU E2E on L40S) |
| **Intact Grounding Head + Exemplar Encoder** (SAM 3 Frozen) | 32.75M | `24.53M` intact `6E/6D` DETR + `segmentation_head` (`20.84M` optional `6E/4D`) + `8.22M` `geometry_encoder` for 1-box visual exemplars |
| **1-Stage SVD Text Encoder** (`OpenCLIP_SVD192_6L` / `12L`) | 29.04M *(47.96M `12L`)* | Image-free rank-192 SVD tower (`9.58M` vocab: `2.64×` vs. `OpenCLIP`, `5.28×` vs. SAM 3; `12.2×` / `7.4×` smaller than `353.7M` teacher) |
| **Total Unified Model (`Ours`)** | **108.9M text-active** *(117.1M 4-modality)* | **`7.9×` smaller text-active (`7.3×` bundled, `224.28 MB` `BF16`) than SAM 3 (`860.1M`)** |

---

## Standalone 4-Modality Deployment (`UnifiedSAM3Predictor`)

Self-contained native `BF16` checkpoint (`checkpoints/unified_efficientvit_sam3_bf16.pt`, `224.28 MB`, verified `0.015%` box, `0.002%` text, and `0.003%` visual-exemplar mIoU parity vs. reference with ZERO dependency on `sam3.pt` or OpenCLIP downloads):

```python
from predictor import UnifiedSAM3Predictor

pred = UnifiedSAM3Predictor.from_pretrained("checkpoints/unified_efficientvit_sam3_bf16.pt", device="cuda")
pred.set_image(rgb_image, compute_grounding=True)          # single 7.1 ms shared 768^2 pass
box_mask, iou = pred.predict_box(box_xyxy)                 # 1. Interactive bounding boxes
click_mask, iou, lr = pred.predict_points(pts, lbls, return_logits=True)
refined_mask, iou = pred.predict_points(pts3, lbls3, mask_input=lr)  # 2. Stateful clicks
text_out = pred.predict_text(["red double decker bus", "brick wall"], threshold=0.35)  # 3. Open-vocab text
exemplar_out = pred.predict_exemplar(seed_box_xyxy, threshold=0.35)  # 4. 1-box visual-exemplar discovery
```

---

## Zero-Shot Results Across All 4 Modalities (NVIDIA L40S)

### 1. Interactive Points & Boxes (Fair Stateful `mask_input` 3-Click Protocol Across All Models)

| Model | E2E / Int. Params | L40S GPU Latency | COCO AP (`AP_S`) | GT-Box | COCO 1-pt (`S / M / L`) | COCO 3-pt *(Stateless)* | HQSeg Box | HQSeg 1-pt | HQSeg 3-pt *(Stateless)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SAM 3 Teacher (`1008²`)** | 860.1M / 461.8M | 58.3 ms (`17.2 img/s` B=8) | **46.9** (29.4) | 78.7 | **67.1** (**63.7** / **70.8** / 67.6) | **80.8** *(75.0)* | **79.5** | 56.4 | **84.7** *(76.0)* |
| **SAM-ViT-H (`1024²`)** | — / 641.1M | 126.5 ms (`7.2 img/s` E2E) | 46.6 (**30.4**) | 78.3 | 59.0 (57.3 / 61.9 / 57.9) | 78.2 *(73.9)* | 73.8 | 53.4 | 83.2 *(79.3)* |
| **EfficientViT-SAM-L1 (SAM 1)** | — / 47.7M | 9.6 ms (`418.6 img/s` B=16) | 46.2 (28.7) | **79.6** | 57.0 (49.4 / 60.8 / 64.2) | 74.1 *(74.3)* | 78.9 | 58.1 | 79.5 *(81.3)* |
| **Unchanged `L1` + SAM 3 KD** | — / 47.7M | **7.4 ms** (`488.7 img/s` B=16) | 37.4 (18.0) | 70.8 | 58.8 (42.2 / 67.1 / **74.8**) | — *(69.1)* | 71.7 | 66.4 | — *(73.8)* |
| **Ours (Canonical `768²`)** | **108.9M / 55.3M** | **9.07 ms** (`119.5 img/s` B=8) | 43.5 (25.6) | 76.3 | **64.7** (53.6 / 70.7 / 74.7) | **77.7** *(72.7)* | **79.2** | **66.5** | **82.7** *(77.4)* |

### 2. Open-Vocabulary Text, Zero-Shot Visual Exemplars & 9-Tower Scaling (`768²`, Intact `6E/6D`)

| Configuration (`500` COCO + `600` Unseen + `1,432` Exemplars) | Text-Act. M | L40S E2E (`N=32` c/s) | COCO (`τ=.50 / .35`) | Neg FP (`τ=.50`) | Unseen (`τ=.50 / .35`) | Exemplar Union (`All / Multi / Non-Seed`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SAM 3 Teacher (`24L` `353.7M`, `1008²`, `6E/6D`) | 860.1M (`1.0×`) | `75.5 ms` (`84.9 c/s`) | **66.7** *(τ=.50)* | **0.5%** | 100.0% *(ref)* | **74.7% / 70.2% / 54.0%** |
| Ours + Exact `24L` Teacher Text (`6E/6D` Upper Bound) | 433.6M (`2.0×`) | `27.2 ms` (`136.3 c/s`) | 56.1 / 58.1 | 1.7% | 63.6% / **70.1%** | — |
| `OpenCLIP_Full_12L` (`63.7M`, `25.3M` Full-512 Vocab) | 143.5M (`6.0×`) | `27.2 ms` (`136.3 c/s`) | **56.7** / 58.0 | **1.4%** | 62.5% / 65.1% | — |
| **`OpenCLIP_SVD192_12L` (`48.0M`, `9.58M` Lossless SVD)** | 127.8M (`6.7×`) | `27.2 ms` (`136.3 c/s`) | 56.5 / 58.0 | 1.5% | **63.1% / 66.4%** | **65.6% / 51.4% / 15.1%** |
| `OpenCLIP_SVD64_12L` (`41.6M`, `3.19M` `7.9×` Smaller Vocab) | 121.4M (`7.1×`) | `27.2 ms` (`136.3 c/s`) | 56.4 / **58.1** | **1.4%** | 59.6% / 58.7% | — |
| `OpenCLIP_SVD192_6Lx2` (`29.0M`, Weight-Shared `12` Hops) | 108.9M (`7.9×`) | `27.2 ms` (`136.3 c/s`) | 56.6 / 58.0 | 1.7% | 59.3% / 63.7% | — |
| **`OpenCLIP_SVD192_6L` (`29.0M`, 1-Stage Default, `6E/6D`)** | **108.9M (`7.9×`)** | **`27.2 ms` (`136.3 c/s`)** | 56.5 / 57.9 | 1.7% | **60.3% / 64.4%** | **65.6% / 51.4% / 15.1%** |
| `OpenCLIP_SVD192_6L` (`6E/4D` Early-Exit Speed Ablation) | **105.2M (`8.2×`)** | **`23.5 ms` (`151.1 c/s`)** | 56.2 / 58.1 | 1.7% | 59.7% / 64.4% | 63.7% / 49.4% / 13.8% |

---

## Reproducing Figures & Builds

```bash
# Regenerate clean STIX-serif PDF/PNG figures from canonical JSONs in results/
python3 src/generate_single_purpose_plots_cpu.py

# Compile final NeurIPS report and 36x24 conference poster
pdflatex report.tex && bibtex report && pdflatex report.tex && pdflatex report.tex
pdflatex poster.tex && pdflatex poster.tex
```

> **Note:** Checkpoints and raw dataset archives are excluded via `.gitignore`; active training/evaluation/export scripts live in `src/`, ORCD Slurm scripts in `cluster_scripts/`, and earlier experimental iterations in `archive/`.
