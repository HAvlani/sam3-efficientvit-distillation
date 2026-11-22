# Report & Presentation Guide: Distilling SAM 3 into EfficientViT-SAM
**Authors:** Nicole Lipschitz, Arjun Melwani, Harshil Avlani

---

## 1. The 3-Part Storyline

### Part 1 — Two-Step SAM 3 Distillation (Zero Latency Overhead)
- **Motivation:** `EfficientViT-SAM` (`L0` / `L1`) runs `16×` faster than `SAM 3` on an H100 GPU (`761.6` vs. `47.9 img/s`), but distilling `SAM 1` leaves it with poor single-click part-versus-whole disambiguation and coarse edges on thin structures.
- **Method (`main.tex` §2):** We keep the student architecture unchanged and train on a `50K`-image subset (`35K` COCO + `15K` HQSeg) in two steps:
  1. **Step 1 (Feature Alignment, $\mathcal{L}_{\text{feat}}$):** Align the student encoder $f_\theta$ to cached, LayerNormed `SAM 3` image features (`256×64×64` in `FP16`).
  2. **Step 2 (End-to-End Mask Distillation, $\mathcal{L}_{\text{out}}$):** Fine-tune $(f_\theta, p_\phi, d_\phi)$ on boxes, ambiguous single clicks (`K=3` min-loss), and corrective clicks using binary `SAM 3` masks (`20*Focal + Dice`), temperature-scaled soft boundary logits ($\tau=2.0, \lambda_{\text{kd}}=0.15$), IoU score regression, local `128×128` box-crop supervision, and quality filtering to skip noisy teacher predictions.
- **Headline Result:** At **identical inference speed (`761.6 img/s`) and size (`34.8M` params)**, `Ours (L0, FP16)` boosts `HQSeg-44K` 1-click mIoU from `57.4% → 70.1%` (`+12.7`), 1-click Boundary IoU from `48.7% → 59.0%` (`+10.3`), `HQSeg` box mIoU from `78.2% → 79.6%` (`ThinObject-5K`: `76.2% → 85.2%`), and `COCO` 1-click mIoU from `55.6% → 58.1%` (`62.3% → 74.2%` on Large objects). `Ours (L1, FP16)` achieves similar gains (`57.0% → 59.0%` COCO 1-click, `58.1% → 70.0%` HQSeg 1-click).

### Part 2 — Focused Ablations & Trade-Offs
- **Why Both Steps Are Needed (`ablation_table.tex`, `ablation_bar_chart.pdf`):**
  1. *Step 1 alone* cuts normalized feature MSE by `87%` (`1.92 → 0.25`), but drops segmentation accuracy to `8.0%` because rotating $f_\theta$ to `SAM 3` breaks compatibility with the frozen `SAM 1` decoder.
  2. *Hard pseudo-masks* recover the decoder and surpass `SAM 1` on clicks (`67.3%` HQSeg 1-click), and *soft boundary logits* sharpen contours further (`68.4%` HQSeg 1-click, `59.4%` COCO 1-click).
  3. *Teacher quality filtering + local box crops* prevent the student from copying `SAM 3`'s occasional wireframe/small-box failures (`~38%` of prompts), lifting `HQSeg` box mIoU from `74.8% → 79.6%` (`ThinObject-5K` `77.1% → 85.2%`).
- **Honest Limitation:** `COCO` tight-box AP (`38.4` vs. `45.7` baseline) drops on small `<32×32` objects (`APS`) because our `50K` `512×512` run uses `0.45%` of `SA-1B`'s `11M` `1024×1024` training scale and `SAM 3`'s `14×14` ViT patches slightly smooth tiny-object features when interpolated to `64×64`.

### Part 3 — TinyML Compression: Pushing Size and Speed for Edge Deployment
- **Quantization (`quantization_ablation.pdf`):** Folding `BatchNorm` into `Conv` layers and applying naive post-training quantization (`PTQ`) degrades linear-attention blocks (`48.8%` COCO 1-click at `INT8`; `12.5%` collapse at `4-bit`). Running just `1,000` steps (~4 minutes) of Straight-Through Estimator quantization-aware self-distillation (`QAT`) recovers float accuracy:
  - **`Ours (L0, INT8 QAT)` (`33.6 MB`, `4×` smaller):** `58.1%` COCO 1-click, `79.6%` HQSeg box, `69.9%` HQSeg 1-click (lossless).
  - **`Ours (L0, 4-bit QAT)` (`20.9 MB`, `6.4×` smaller than `L0`, `165×` smaller than `SAM 3`):** `57.5%` COCO 1-click, `79.3%` HQSeg box, `69.6%` HQSeg 1-click — still beating the `133 MB` `SAM 1` baseline across all three benchmarks.
- **Smaller Backbone (`Ours-Tiny B0`):** Distilling into an ultra-compact `EfficientViT-SAM-B0` (`5.14M` params, `1.07M` encoder, `1.98 GMACs`) + QAT reaches **`2,114.3 img/s` (`44×` faster than `SAM 3`)** in just **`5.2 MB` (`INT8`) / `4.7 MB` (`4-bit`, `729×` smaller than `SAM 3`)**, retaining `54.5%` HQSeg 1-click mIoU and `59.6%` COCO Large 1-click mIoU.

---

## 2. Main Results Table (`main_results_table.tex` / `main_results_summary.csv`)

| Model | Params | GMACs | Size (MB) | H100 Img/s | COCO AP | COCO 1-pt | COCO 1-pt$_L$ | HQ Box | HQ 1-pt | HQ 1-pt BIoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SAM 3 (Teacher)` | `860.1M` | — | `3,450.0` | `47.9` | `46.9` | `67.1` | `67.6` | `79.5` | `56.4` | `49.6` |
| `EfficientViT-SAM-L0 (SAM 1)` | `34.8M` | `34.8` | `133.0` | `761.6` | `45.7` | `55.6` | `62.3` | `78.2` | `57.4` | `48.7` |
| `EfficientViT-SAM-L1 (SAM 1)` | `47.7M` | `49.0` | `182.1` | `626.6` | `46.2` | `57.0` | `64.2` | `78.9` | `58.1` | `49.9` |
| **`Ours (L0, FP16)`** | `34.8M` | `34.8` | `133.0` | `761.6` | `38.4` | **`58.1`** | **`74.2`** | **`79.6`** | **`70.1`** | **`59.0`** |
| **`Ours (L1, FP16)`** | `47.7M` | `49.0` | `182.1` | `626.6` | `38.7` | **`59.0`** | **`75.1`** | **`79.5`** | **`70.0`** | **`59.0`** |
| **`Ours (L0, INT8 QAT)`** | `34.8M` | `34.8` | **`33.6`** | `747.3` | `38.3` | **`58.1`** | **`74.2`** | **`79.6`** | **`69.9`** | **`58.8`** |
| **`Ours (L0, 4-bit QAT)`** | `34.8M` | `34.8` | **`20.9`** | `747.3` | `37.8` | **`57.5`** | **`73.6`** | **`79.3`** | **`69.6`** | **`58.3`** |
| **`Ours-Tiny (B0, INT8 QAT)`** | **`5.1M`** | **`2.0`** | **`5.2`** | **`2,114.3`** | `27.7` | `43.4` | `59.5` | `64.8` | `54.5` | `39.8` |
| **`Ours-Tiny (B0, 4-bit QAT)`** | **`5.1M`** | **`2.0`** | **`4.7`** | **`2,114.3`** | `27.5` | `43.3` | `59.6` | `64.6` | `54.1` | `39.5` |

---

## 3. Clean Figure & Slide Deck Map (`results/`)

1. **Pipeline Diagram:** Figure 1 in `main.tex` (Step 1 Feature Distillation → Step 2 Mask Distillation).
2. **Hero Speed & Size Frontier:** `pareto_frontier.pdf` — `(a)` Accuracy vs. H100 Throughput (`48 → 762 → 2,114 img/s`) and `(b)` Accuracy vs. Footprint (`3,450 MB → 21 MB → 4.7 MB`).
3. **Component Ablation (`L0`):** `ablation_bar_chart.pdf` + `ablation_table.tex` — `SAM 1` → `Feature KD Only` → `+ Hard Masks` → `+ Soft Logits` → `+ Filtered Masks (Ours)`.
4. **Quantization Ablation (`L0`):** `quantization_ablation.pdf` — Post-training `INT8`/`4-bit` drop vs. 4-minute QAT recovery.
5. **Training Convergence:** `training_curves.pdf` — Step 1 `LN-MSE` decay (`L0`, `L1`, `B0`) and Step 2 validation recovery.
6. **Qualitative Visuals:** `qualitative_coco_ambiguity.pdf` (1-click whole-object disambiguation on COCO) and `qualitative_1click_comparison.pdf` (thin structures on HQSeg-44K).

---

## 4. File-Name Mapping Appendix (Paper Name → Synced Checkpoint & Eval JSON)

| Clean Paper Name | Checkpoint (`results/checkpoints/`) | Eval JSON (`results/`) |
| :--- | :--- | :--- |
| `SAM 3 (Teacher)` | *(ORCD `sam3.pt`)* | `eval_sam3_teacher.json` |
| `EfficientViT-SAM-L0 / L1 (SAM 1)` | *(Official pretrained)* | `eval_baseline_l0.json`, `eval_baseline_l1.json` |
| `Ours (L0 / L1, FP16)` | `dereg_kd_l0.pt`, `dereg_kd_l1.pt` | `eval_dereg_kd_l0.json`, `eval_dereg_kd_l1.json` |
| `Ours (L0, INT8 / 4-bit QAT)` | `qat_int8_l0.pt`, `qat_w4_l0.pt` | `eval_qat_int8_l0.json`, `eval_qat_w4_l0.json` |
| `Ours-Tiny (B0, Float / INT8 / 4-bit)` | `dereg_kd_b0.pt`, `qat_int8_b0.pt`, `qat_w4_b0.pt` | `eval_dereg_kd_b0.json`, `eval_qat_int8_b0.json`, `eval_qat_w4_b0.json` |
| *Ablations (`L0`)* | `feat_kd_l0.pt`, `hard_mask_kd_l0.pt`, `full_kd_l0.pt`, `ptq_int8_l0.pt`, `ptq_w4a8_l0.pt` | `eval_feat_kd_l0.json`, `eval_hard_mask_kd_l0.json`, `eval_full_kd_l0.json`, `eval_quant_int8_l0.json`, `eval_quant_w4a8_l0.json` |
