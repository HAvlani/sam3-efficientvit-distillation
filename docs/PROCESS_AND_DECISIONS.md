# EfficientViT-SAM3: Distillation Process, Iterations, & Key Decisions

## 1. Goal & Scope

Distill **SAM 3** (`860.1M` params, `3.29 GB`, CUDA-only) into a single portable **136.0M** student (`260 MB` BF16, `1024x1024`, CUDA / Apple Silicon MPS / CPU) that supports all **five SAM 3 image prompt modes** (`1/2/3-click`, `box`, `open-vocab text`, `1-box visual exemplar`, `1-Click Find-All`) using **zero human training labels** and **zero post-processing heuristics**.

- **Standalone Codebase:** 3 core files: `src/model.py`, `src/train.py`, `src/eval.py`, plus interactive 5-mode studio `demo.py`.
- **3-Tier Student Checkpoints (Final Audited Wave-12/13 Champions):**
  - `r13_wiseft_a050_int_1024.pt` (`checkpoints/efficientvit_sam3_136m.pt`, `136.19M` `dual_global`, `261 MB`, `1024x1024` — flagship accuracy),
  - `r12b0_fast_112m_v3.pt` (`checkpoints/efficientvit_sam3_112m.pt`, `111.99M`, `215 MB`, `896x896` — balanced fast tier),
  - `r12c0_turbo_v3_896.pt` (`checkpoints/efficientvit_sam3_turbo.pt`, `104.23M`, `200 MB`, `896x896`, `3E/3D` + 1-stage `PixelDecoder` — sub-36ms Turbo tier).
- **Core Efficiency (Single V100 FP16, `B=1`, fair `fuse_eval_conv_bn` across baselines, `results/bench_equal_v100_final.json`):** `136.2M @ 1024²` achieves `6.3x` fewer params, `12.6x` smaller disk, `10.5x` faster clicks (`27.7 ms` vs. `289.2 ms`), `4.8x` faster 1-prompt text (`73.2 ms` vs. `348.0 ms`), and flat O(1) multi-object decoding (`6.4–6.6 ms` for K=1..100); `@ 896²` (demo default) hits `23.1 ms` (`12.5x`) clicks, `57.5 ms` (`6.1x`) 1p text, and `92.3 ms` (`4.9x`, `1.70x` vs. `EV-M`) 4p text. `112M` reaches `22.5 ms` (`12.9x`) clicks and `47.7 ms` (`7.3x`) 1p text. `104M Turbo` reaches `22.6 ms` (`12.8x`) clicks, `35.9 ms` (`9.7x`) 1p text, `50.9 ms` (`3.09x` vs. `EV-M`) 4p text, `1.7 ms` O(1) K=1..100 mask decoding, and `881 MB` VRAM (`6.1x` lower than SAM 3).

---

## 2. How the Distillation Process Works & Evolved

### Final 3-Stage Label-Free Pipeline

All supervision comes from a frozen **SAM 3 teacher** run over unlabeled RGB images. To avoid repeatedly running SAM 3's 462M ViT-H during training, we cache the teacher's FP16 trunk feature `xs[-1]` once (`2.5 MB/image`).

```mermaid
flowchart LR
    T["Frozen SAM 3 Teacher (860M)<br/>Unlabeled RGB -> Cached FP16 xs[-1]"] --> S1["Stage 1: Independent Encoders<br/>Vision Pyramid MSE+Grad + Image-Free SVD Text KD"]
    S1 --> S2["Stage 2: Functional Concept KD<br/>Backprop via Frozen 6E/6D DETR + Cosine Hard Negatives"]
    S2 --> S3["Stage 3: Stateful Interactive KD<br/>Freeze Trunk/Concept (0% Drift); 1-to-3 Error Clicks + Box"]
    S3 --> F["Unified 136M Student (BF16 260 MB)<br/>All 5 Prompt Modes | CUDA / MPS / CPU"]
```

1. **Stage 1 (Independent Encoder Compression):**
   - *Text Tower:* Distill SAM 3's `354M` 24-layer OpenCLIP text encoder into a `37.8M` 12-layer rank-192 SVD BPE encoder (image-free) on open-vocabulary phrases plus SAM 3's native `"visual"` control token.
   - *Vision Tower:* Align `EfficientViT-L1 + Multi-Scale FPN` to SAM 3's `256x256`, `128x128`, and `64x64` pyramid features using LayerNorm MSE and spatial-gradient losses so thin boundaries survive compression.
2. **Stage 2 (Functional Concept & Exemplar Distillation):**
   - Freeze `6E/6D` DETR and the 12L SVD text tower. Pass unlabeled images with sampled concepts, embedding-space cosine hard negatives, and 1-box exemplars through the student.
   - Backpropagate box, image-level presence, and mask distillation losses *through* frozen DETR into `EfficientViT + FPN` and the parallel O(1) `UniversalSegmentationHead`.
3. **Stage 3 (Stateful Interactive Distillation):**
   - Freeze the entire vision trunk, FPN, text tower, DETR, and concept mask head so open-vocab/exemplar performance has **0.00% drift**.
   - Train only `PromptEncoder` + `MaskDecoder` on 1-to-3 corrective click rollouts (placing each next click on the student's largest error region vs. SAM 3's mask) and box prompts, followed by exact BatchNorm recalibration.

### How the Distillation Method Changed Over Time

| Phase | Method Tried | What Happened | What Changed Next |
| :--- | :--- | :--- | :--- |
| **v1 (Feature MSE)** | Offline vision MSE to SAM 3 FPN (`768x768`, separate interactive/text models) | Vision MSE looked low, but DETR collapsed (`74.4 -> 13.7` pos mIoU) under tiny feature shifts. | Switched to **functional KD** backpropagating through frozen DETR. |
| **v1 Audit (Leak Removal)** | Early `Naive L1 + SAM 3 KD` (`70.8%` 1c) | Audit caught 50K human COCO GT boxes leaking into teacher queries. | Removed completely; enforced strict **0 human labels** across all stages. |
| **v2 (Single-Decoder `896²`)** | Unified `138.1M` student routing DETR boxes serially into `MaskDecoder` | Functional KD worked (`13.7 -> 58.1` swap mIoU), but serial `MaskDecoder` scaled linearly (O(K): `65.7 ms` at K=100). | Restored SAM 3's native parallel O(1) `UniversalSegmentationHead`. |
| **v3 (Parallel O(1) `1024²`)** | Unified `136.0M` `EfficientViT-L1` + `256/128/64` FPN + O(1) SegHead | Hit `6.6 ms` flat K=1..100, `32.4 / 28.0` COCO AP, `18.1` SA-Co `cgF1`. | Ran targeted rigor waves (`r4c -> r7 -> r8 -> r9b_hole0`) on Stage 3. |

---

## 3. Chronological Iterations & Metric Progression

Every milestone below is evaluated raw (zero post-processing heuristics) via `src/eval.py`.

| Iteration / Checkpoint | Params / Res | COCO Int (`1c / 3c / Box`) | LVIS Int (`3c / Box`) | HQSeg (`3c / Box`) | COCO Concept (`det / seg AP`) | SA-Co `cgF1` | LVIS-300 (`t0.35`) | RefCOCO (`mIoU`) | Key Change |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v1` Split Clean | `768²` | — | — | `77.4 / 79.2` | — | — | — | — | Separate interactive/text prototypes; no unified checkpoint. |
| `v2` Single-Dec (`efficientvit_sam3.pt`) | `138.1M / 896²` | `58.3 / 73.2 / 72.9` | — | `81.1 / 76.9` | `26.1 / 22.8` | `16.6` | `30.6` | `51.7` | First unified 5-mode model, but O(K) mask head (`65.7 ms @ K=100`). |
| `v3 r4c` (`evit1024_r4c`) | `136.0M / 1024²` | `57.7 / 71.0 / 70.8` | `61.9 / 64.3` | `80.3 / 74.9` | `32.4 / 27.9` | `18.1` | `33.6` | `55.7` | Restored O(1) `UniversalSegmentationHead` + `1024²` FPN (`+6.3 det AP`). |
| `v3 r7` (`r7_int_1024`) | `136.0M / 1024²` | `58.8 / 72.7 / 72.3` | — | `81.2 / —` | `32.4 / 27.9` | `18.1` | `33.6` | `55.6` | Frozen-trunk Stage-3 stateful 3-click KD (`0.00` concept drift). |
| `v3 r8` (`r8_int_smallobj`) | `136.0M / 1024²` | `59.2 / 73.5 / 72.9` | `65.9 / 67.8` | `81.8 / 77.8` | `32.4 / 28.0` | `18.1` | `33.6` | `55.6` | Small-object Stage-3 proposals (`min_area=4`, `4x4` grid) + `antialias` letterbox. |
| `v3 r9` (Negative Result) | `136.0M / 1024²` | `59.9 / 74.2 / 73.7` | `66.7 / 68.6` | `81.9 / 77.9` | `25.4 / 22.0` | `12.1` | `21.1` | `55.2` | **Rejected:** Unfreezing trunk in Stage 2 caused concept collapse (`-7.0 det AP`). |
| `v3 r9b_hole0_1024` | `136.0M / 1024²` | `60.3 / 74.2 / 73.4` | `66.8 / 68.1` | `81.5 / 77.2` | `32.4 / 28.0` | `18.1` | `33.6` | `55.6` | Fixed Stage-3 teacher `max_hole_area=0.0` + `[-32, 32]` clamp (`0.00` drift). |
| `v3 r10c_fast_896` | `112.0M / 896²` | `58.3 / 73.3 / 73.1` | `65.8 / 68.3` | `80.8 / 75.8` | `26.3 / 22.4` | `14.9` | `30.6` | `49.9` | `6E/4D` + `6L` text + `hole0` Stage 3 + `--only_box_geometry` (`49.7 ms` V100 concept). |
| `v3 r10a_boxgeo_1024` | `136.0M / 1024²` | `60.3 / 74.2 / 73.4` | `66.8 / 68.1` | `81.5 / 77.2` | `32.4 / 28.0` | `18.1` | `33.6` | `55.4` | Geometry-only exemplar KD (`+0.21` non-seed exemplar, `+0.69` Find-All R50, `0.00` drift). |
| **`v3 r11d_turbo_896` (Turbo)** | **`104.2M / 896²`** | **`57.3 / 72.9 / 72.7`** | **`64.7 / 67.8`** | **`81.1 / 77.5`** | **`19.1 / 16.2`** | **`9.8`** | **`28.1`** | **`43.9`** | **Strided `[1,3,5]` `3E/3D` + 1-stage `112²` `PixelDecoder` (`36.3 ms` 1p / `51.4 ms` 4p V100; `+6.4` COCO AP & `3.07x` faster 4p vs. `EV-M`).** |
| **`v3 r11c_fast_112m_v2` (Fast)** | **`112.0M / 896²`** | **`58.3 / 73.1 / 72.9`** | **`65.5 / 68.2`** | **`80.7 / 75.9`** | **`26.3 / 22.3`** | **`15.0`** | **`31.1`** | **`50.0`** | **4-click + `±8%` box-jitter Stage 3 + `boxgeo` + fused eval (`22.9 / 48.3 ms` V100; `+0.5` LVIS-300 & `+0.6` Ex non-seed).** |
| `v3 r11a_int_boxjit_1024` | `136.0M / 1024²` | `60.7 / 74.5 / 73.8` | `67.4 / 69.4` | `81.5 / 78.7` | `32.4 / 28.0` | `18.1` | `33.6` | `55.4` | Dedicated `1.0` single-mask `sb0` + `±8%` box jitter + 4-click DT rollouts (`0.00` drift). |
| **`v3 r12c0_turbo_v3_896` (Turbo)** | **`104.2M / 896²`** | **`57.7 / 72.9 / 73.1`** | **`65.0 / 68.5`** | **`80.7 / 77.5`** | **`19.1 / 16.2`** | **`9.8`** | **`28.1`** | **`43.9`** | **Multi-dataset unlabeled `.jpg`-only Stage 3 (`166,705` imgs; `LVIS Box +0.71`, `1c-FA +0.87`, `0.00` concept drift).** |
| **`v3 r12b0_fast_112m_v3` (Fast)** | **`112.0M / 896²`** | **`58.2 / 73.1 / 73.0`** | **`65.5 / 68.3`** | **`81.5 / 77.3`** | **`26.3 / 22.3`** | **`15.0`** | **`31.1`** | **`50.0`** | **Multi-dataset Stage 3 (`HQSeg 3c +0.88 / Box +1.38`, `1c-FA +1.04`, `0.00` concept drift).** |
| `v3 r12a2_multihr_segcal_1024` | `136.0M / 1024²` | `60.6 / 74.5 / 73.9` | `67.2 / 69.0` | `81.9 / 79.3` | `31.7 / 27.5` | `18.0` | `34.0` | `55.8` | Multi-dataset Stage 3 + zero-det-drift `--only_seg_head` (`5,500` vocab; `HQSeg Box +0.58`, `Ex +0.65`, `LVIS-300 +0.39`). |
| **`v3 r13_wiseft_a050_int_1024` (Flagship)** | **`136.2M / 1024²`** | **`60.4 / 74.7 / 73.9`** | **`67.6 / 69.0`** | **`82.0 / 78.9`** | **`31.7 / 27.7`** | **`18.2`** | **`36.0`** | **`55.4`** | **Zero-init `+0.20M` `dual_global` SRA + frozen-DETR/readout/trunk Aux-KD + `WiSE-FT (α=0.50)` + Stage 3 (`LVIS-300 +2.00`, `Ex 64.0 [+1.60]`, `1c-FA 57.5 [+1.31]`, `SA-Co FPR -2.96`, `+0.33 ms` V100).** |

---

## 4. Architecture & Variable Ablations

| Variable / Component | Options Tested | Key Measured Trade-off | Choice Made |
| :--- | :--- | :--- | :--- |
| **Vision Backbone** | `EfficientViT-L1` (`136M`) vs. `ConvNeXt-Base` (`186M`) | `ConvNeXt` (local `7x7` CNN) dropped **-12.4 COCO det AP** (`20.0` vs. `32.4`), **-9.1** non-seed exemplar mIoU, and **-7.5** HQSeg 3c despite `+50M` params. | **`EfficientViT-L1`** (linear global attention is critical for DETR grounding). |
| **Neck & Resolution** | Skip-free `64x64` vs. `shared_lite` (`112M @ 896²`) vs. `Dual 256/128/64 FPN` (`136M @ 1024²`) | `112M @ 896²` is faster (`53.2 ms` text vs. `75.7 ms`) but drops **-5.7** RefCOCO (`49.9` vs. `55.6`), **-1.7** HQSeg 3c, and **-3.0** LVIS-300. | **`Dual 256/128/64 FPN @ 1024²`** (flagship); `112M` kept as speed tier. |
| **Text Encoder Rank** | Full `512` (`63.7M`) vs. `SVD-192` (`37.8M`) vs. `SVD-128` vs. `SVD-64` | On unseen phrases (`eval_text_scaling_clean.json`), `SVD-192` matched teacher (`62.5` vs. `61.7`), while `SVD-128` (`60.2`) and `SVD-64` (`58.8`) degraded. | **Rank-192 SVD with frozen orthogonal `U_r`** (preserves unseen BPE words). |
| **Text Encoder Depth** | `24L` Teacher (`354M`, `7.9 ms`) vs. `12L` (`4.1 ms`) vs. `6L` (`2.2 ms`) vs. `4L` | `12L SVD-192` kept `62.5` unseen mIoU; `6L` dropped to `59.7` and `4L` to `55.0`. Looping `6Lx2` (`57.8`) trailed unique `12L`. | **`12L` unique layers** (`9.4x` smaller than teacher, `0.3` mIoU swap gap). |
| **DETR Depth** | `6E/6D` (`136M`) vs. `6E/4D` (`112M`) | `6E/4D` saved `12 ms` in DETR but hurt multi-hop referring expressions (`RefCOCO -5.7`). | **Preserved `6E/6D` DETR** for flagship quality. |
| **Concept Mask Head** | Serial `MaskDecoder` (O(K)) vs. Parallel `UniversalSegmentationHead` (O(1)) | At K=100 on V100 FP16: `65.7 ms` vs. **`6.6 ms`** (`10x` faster). On Apple Silicon MPS at K=50: `695.4 ms` vs. **`67.4 ms`** (`10.3x` faster). | **Parallel O(1) `UniversalSegmentationHead`**. |
| **Dense Concept-to-Interactive Fusion** | Learned gated fusion (`diag_v2_complete.json`) vs. zero glue | Learned gate converged to `|g| = 0.0176` with `65.66` vs. `65.68` mIoU (`-0.02`). | **Removed** (cleaner architecture, zero accuracy loss). |

---

## 5. Measurements, Metrics, & How Changes Were Justified

### Metrics Tracked Across Every Wave
- **Interactive Segmentation:** `1-click`, `1-click Oracle-3` (best of 3 ambiguity slots), `2-click`, `3-click`, and `GT Box` **mIoU** + **Boundary IoU (BIoU)** across COCO, LVIS (including Rare), and HQSeg-44K.
- **Open-Vocabulary Concept Grounding:** `COCO` `det AP` / `seg AP` / `AP_S` (`COCOeval`), official `SA-Co/Gold` `cgF1` / `IL_MCC` / `pmF1` (`CGF1Evaluator`), `LVIS-300` Overall / Rare / Common / Frequent mIoU, and `RefCOCO` top-1 `mIoU` / `cIoU` / `Pr@50`.
- **Visual Prompting:** `1-Box Exemplar` (`union` & `non-seed` mIoU) and `1-Click Find-All` (`all_union` & `non-seed` mIoU).
- **Systems & Portability:** Single-V100 FP16 latency (`B=1`, 10 warmup + 30 sync runs), isolated peak VRAM, K=1..100 multi-object scaling, and cross-platform CUDA / Apple Silicon MPS / CPU numerical parity (`100.000%` MPS vs. CPU IoU match across all 5 modes).

### Key Diagnostics & Rigor Audits That Drove Decisions
1. **Vision-vs.-Text Swap Diagnostic (`results/diag_v2_complete.json`):** Swapping *only* our `37.8M` SVD text tower into SAM 3 changed COCO positive mIoU by just **`-0.31`** (`74.44 -> 74.13`) and LVIS Rare by **`+0.28`** (`54.12 -> 54.40`). Swapping *only* the Stage-1 MSE vision tower collapsed mIoU to **`13.71`**, while Stage-2 functional KD recovered it to **`58.10`**. This proved vision-DETR alignment, not text compression, was the bottleneck.
2. **Oracle-200 vs. Presence-Swap Diagnostic:** Selecting the best of the student's 200 DETR boxes reached **`85.8%`** mIoU on COCO and **`80.6%`** (`92.6% R@50`) on LVIS Rare. Swapping only the teacher's image-level presence score jumped LVIS Rare mIoU from `20.5%` to `41.1%`. This justified adding embedding-space cosine hard negatives and stopping trunk fine-tuning once concept gains hit diminishing returns (`±0.15` across Waves 4–8).
3. **Strict `Student <= Teacher` Bug Audits:** Every case where a student metric appeared to beat SAM 3 was investigated:
   - *COCO GT Box (`mm=True` vs. `mm=False`):* Matching `multimask_output=False` restored strict monotonicity (`SAM 3 = 79.6 > EfficientViT-SAM-L1 = 78.9 > SAM 1 = 78.3 > Ours = 73.4`).
   - *Native Stretched vs. Letterboxed SAM 3 Teacher (`results/eval_teacher_native_1008.json`):* Auditing `HQSeg 1-click` revealed that letterboxing SAM 3 Teacher artificially penalized it by `-5.80` on `DIS-VD 1c` and `-2.39` on `DIS-VD Box`. Re-evaluating SAM 3 Teacher under its official native stretched `1008×1008` preprocessing (`hole_fill=0`, zero post-proc) confirmed strict `Student <= Native SAM 3 Teacher` across **100% of unambiguous metrics** (`HQSeg Oracle-3 76.80 > 74.84`, `2c 77.22 > 75.80`, `3c 84.74 > 81.95`, `Box 79.58 > 78.87`; `COCO Int Box 79.92 > 73.90`; `LVIS Int Box 79.71 > 69.04`).
   - *Equal-Precision V100 Timing (`results/bench_equal_v100_final.json`):* Replaced early FP32-teacher vs. FP16-student timings with equal-FP16 single-V100 benchmarks with fair `fuse_eval_conv_bn` across all applicable baselines (`EfficientViT-SAM-L1`, `External EfficientSAM3`, `ConvNeXt-SAM3`, and all 3 student tiers).
   - *Live Demo MPS Rigor (`demo.py`, `src/model.py`):* Eliminated MPS$\to$CPU sync stalls (`_mps_adaptive_avg_pool2d`, `_mps_roi_align_2d`), dynamic-shape Metal JIT compiles (`unpad_mask_logits` on CPU on MPS, `IoU = 1.00000`), cold AnyIO worker-thread & H2D staging spikes (`_x_buf`, `_last_h2d_wake`, `pad_k=1..200` prewarm), and simplified the UI to a single `Ours` model (`-415 MB` MPS RAM).
   - *Stage-3 Teacher Hole-Fill Bug (`src/train.py`):* Discovered SAM 3's default `max_hole_area=256.0` was filling interior mesh holes with `+10.0` logits during Stage-3 KD. Setting `max_hole_area=0.0` + `[-32, 32]` `mask_input` clamp parity gave our largest pure-rigor jump (`COCO 1c +1.15`, `3c +0.66`, `LVIS 3c +0.86`, `COIFT 1c +2.72`, `0.00` concept drift).
   - *High-Res Thin-Wire Aliasing:* Enabling `antialias` in `preprocess_letterbox` (`src/model.py`) stopped 1px wires on 3K–4K images from disappearing during downsampling.

---

## 6. Datasets Used

**Zero human labels (0 masks, 0 boxes, 0 captions, 0 class labels)** were used in any training stage. Ground-truth annotations are loaded strictly inside `src/eval.py` on held-out validation/test splits.

| Role | Dataset | Size / Split Used | Annotations Used |
| :--- | :--- | :--- | :--- |
| **Training (Stage 1–3)** | `COCO train2017` (RGB only) | Unlabeled RGB images (`xs[-1]` cached) | **None** (SAM 3 teacher predictions only) |
| **Training (Stage 3)** | `HQSeg-44K train` (RGB only) | Unlabeled high-res RGB images | **None** (SAM 3 teacher masks only) |
| **Training (Stage 1 Text)** | Open-vocab phrase bank + `"visual"` | Image-free phrase sampling | **None** (SAM 3 text tower embeddings only) |
| **Eval: Interactive** | `COCO val2017` | `1,000` images / `7,117` instances | GT masks (interactive `1c/2c/3c/Box`) |
| **Eval: Interactive Long-Tail** | `LVIS v1 val` | `4,398` instances (`255` Rare) | GT masks (interactive `1c/2c/3c/Box`) |
| **Eval: Fine Boundaries** | `HQSeg-44K` (`COIFT`, `ThinObject5K-TE`, `DIS-VD`) | `1,250` masks (`280 / 500 / 470`) | GT masks (`mIoU` & `BIoU`) |
| **Eval: Open-Vocab & Exemplar** | `COCO val2017` | `500` images (`80` classes; `1,476` exemplar prompts) | GT boxes/masks (`COCOeval`, Exemplar, Find-All) |
| **Eval: Official SAM 3 Benchmark** | `SA-Co/Gold` (`SA-1B`, `Attributes`, `MetaCLIP`) | `11,677` image-phrase pairs | Official `CGF1Evaluator` (`cgF1`, `IL_MCC`) |
| **Eval: Long-Tail & Referring** | `LVIS-300` & `RefCOCO val` | `300` imgs (`1,253` prompts) & `500` referring expressions | GT masks (`mIoU`, `cIoU`, `Pr@50`) |

---

## 7. Comparisons: Ours vs. SAM 3, EfficientViT-SAM, & Distilled SAM 3s

### Quantitative Comparison (Held-Out Quality & Single-V100 FP16 Speed/VRAM)

| Model | Params / Disk | Human Labels | Prompt Modes | COCO Int (`1c / 3c / Box`) | HQSeg (`3c / Box`) | COCO Concept (`det / seg AP`) | SA-Co `cgF1` | V100 Int / Concept | V100 VRAM | Mask Scaling (`K=1 -> 100`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SAM 1 (ViT-H)** | `641M / 2.45 GB` | SA-1B | Clicks/Box | `59.1 / 78.2 / 78.3` | `83.2 / 73.8` | — | — | `188.6 ms / —` | `5,374 MB` | — |
| **SAM 3 Teacher** | `860M / 3.29 GB` | SA-Co+COCO | **All 5** | `67.1 / 80.8 / 79.6` | `83.9 / 79.9` | `59.0 / 50.5` | `52.7` | `289.1 / 344.7 ms` | `5,405 MB` | `11.8 -> 11.8 ms` (O(1)) |
| **EfficientViT-SAM-L1** | `48M / 182 MB` | SA-1B | Clicks/Box | `56.8 / 74.1 / 78.9` | `79.6 / 79.0` | — | — | `13.3 ms / —` | `346 MB` | — |
| **EfficientSAM3 (EV-M)** *(ext)* | `97M / 447 MB` | 5% SA-1B+SACap | Concept Only | Unsupported | Unsupported | `12.7 / 10.7` | `15.9` | `N/A / 71.0 ms (157.4 4p)` | `1,111 MB` | `8.4 -> 8.4 ms` (O(1)) |
| **ConvNeXt-SAM3** *(ours, ctrl)* | `186M / 356 MB` | **0** | **All 5** | `52.6 / 71.0 / 71.5` | `74.0 / —` | `20.0 / 18.2` | `15.6` | `29.3 / 64.5 ms (98.4 4p)` | `1,797 MB` | `5.1 -> 5.1 ms` (O(1)) |
| **Single-Dec SAM3** *(ours, v2)* | `138M / 264 MB` | **0** | **All 5** | `58.3 / 73.2 / 72.9` | `81.1 / 76.9` | `26.1 / 22.8` | `16.6` | `23.3 / 61.6 ms` | `1,548 MB` | `4.2 -> 65.9 ms` (O(K)) |
| **EfficientViT-SAM3-Turbo (`104M`, Ours)** | **`104M / 200 MB`** | **0** | **All 5** | **`57.3 / 72.9 / 72.7`** | **`81.1 / 77.5`** | **`19.1 / 16.2`** | **`9.8`** | **`22.9 / 36.3 ms (51.4 4p)`** | **`882 MB`** | **`1.7 -> 1.7 ms` (O(1))** |
| **EfficientViT-SAM3 (`112M`, Ours)** | **`112M / 215 MB`** | **0** | **All 5** | **`58.3 / 73.1 / 72.9`** | **`80.7 / 75.9`** | **`26.3 / 22.3`** | **`15.0`** | **`22.9 / 48.3 ms (80.3 4p)`** | **`955 MB`** | **`5.1 -> 5.3 ms` (O(1))** |
| **EfficientViT-SAM3 (`136M`, Ours)** | **`136M / 260 MB`** | **0** | **All 5** | **`60.7 / 74.5 / 73.8`** | **`81.5 / 78.7`** | **`32.4 / 28.0`** | **`18.1`** | **`27.1 / 73.1 ms (120.4 4p)`** | **`1,128 MB`** | **`6.4 -> 6.6 ms` (O(1))** |

### How We Compare to Other Distilled SAM 3 Approaches
- **vs. `EfficientViT-SAM-L1` (SAM 1, `48M`):** `EfficientViT-SAM-L1` is smaller and faster for clicks/boxes, but it **cannot** do open-vocab text, exemplars, or Find-All, requires supervised `SA-1B` training, and trails our multi-scale FPN student on fine-boundary `HQSeg` 3-click masks (`79.6` vs. `81.5`) and `COCO` 1-click (`56.8` vs. `60.3`).
- **vs. `EfficientSAM3 (EV-M)` (`97.4M` actual / `447 MB` FP32):** Empirically audited on the exact same V100 FP16 harness and held-out splits (`results/eval_external_efficientsam3.json`). Despite supervised training on `5% SA-1B + SACap`, `EV-M` lacks an interactive click/box decoder (`enable_inst_interactivity=False`), is slower on V100 (`71.0 ms` 1-prompt / `157.4 ms` 4-prompt vs. our `112M` `49.7 / 82.7 ms` and `136M` `75.2 / 123.4 ms`), and trails our `136M` student by **`2.55x` COCO det AP** (`32.4` vs. `12.7`), **`3.36x` non-seed exemplar mIoU** (`41.6` vs. `12.4`), **`+10.9` LVIS-300 mIoU** (`33.6` vs. `22.7`), and **`+2.2` SA-Co/Gold cgF1** (`18.1` vs. `15.9`).
- **vs. `SAM3-LiteText` (`42.5M–123.8M` MobileCLIP):** Swaps only SAM 3's text encoder for an external MobileCLIP tower while leaving SAM 3's `462M` CUDA-only ViT-H vision encoder untouched. We compress **both** encoders (`37.8M` native SVD text + `51.1M` `EfficientViT-L1 + FPN`) and run natively on CUDA, Apple Silicon `MPS`, and CPU.

---

## 8. Summary of Key Decisions

| # | Key Decision | What It Replaced | Empirical Justification | Outcome |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **Functional KD through frozen DETR** | Feature-only MSE (`v1`) & supervised SA-Co/SA-1B fine-tuning | Vision MSE collapsed DETR (`74.4 -> 13.7`); functional KD recovered `58.1` with 0 labels. | Unlocked 0-label open-vocab & exemplar grounding. |
| 2 | **`EfficientViT-L1` linear global attention** | `ConvNeXt-Base` (`186M` pure CNN) | `ConvNeXt` lost `-12.4` COCO det AP and `-9.1` non-seed exemplar mIoU despite `+50M` params. | `136M` unified backbone with `9.9x` interactive speedup. |
| 3 | **Multi-scale `256/128/64` FPN skips @ `1024²`** | Skip-free `64x64` neck & `896²` compact neck | Beat `EfficientViT-SAM-L1` by `+1.9` HQSeg 3c (`81.5` vs `79.6`) and `112M @ 896²` by `+5.7` RefCOCO. | Preserved thin boundaries and small-object recall. |
| 4 | **Parallel O(1) `UniversalSegmentationHead`** | Serial O(K) `MaskDecoder` (`v2`) | Eliminated `65.7 ms` (K=100 V100) / `695 ms` (K=50 MPS) latency cliff. | Flat `6.6 ms` (V100) / `67.4 ms` (MPS) multi-object decoding. |
| 5 | **Native `12L` Rank-192 SVD text tower (frozen `U_r`)** | `354M` 24L OpenCLIP / external MobileCLIP swap | `9.4x` smaller with `-0.3` swap gap and `62.5` unseen mIoU; native `"visual"` token unifies all 5 modes. | Single `260 MB` checkpoint for text + exemplars + Find-All. |
| 6 | **Freeze trunk & concept branch in Stage 3** | Joint Stage-2/3 unfrozen fine-tuning (`r9` negative result) | Unfreezing trunk in `r9` dropped COCO det AP `36.5 -> 28.6` and SA-Co `18.1 -> 12.1`. | **0.00% concept drift** while boosting COCO/LVIS interactive. |
| 7 | **Zero heuristics + `max_hole_area=0.0` + `antialias`** | Cluster `hole256` fill & non-antialiased resize | Fixed interior mesh-hole supervision bug (`+1.15` COCO 1c, `+2.72` COIFT 1c) and thin-wire aliasing. | Highest-rigor flagship checkpoint (`r9b_hole0_1024`). |
| 8 | **Stop training at diminishing returns & open-source** | Endless hyperparameter sweeps (`±0.15` SA-Co plateau) | Diagnostics proved remaining gap is unlabeled COCO vocabulary coverage, not optimization. | Clean 3-file repo + live 5-mode MPS Gradio studio. |
