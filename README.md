# Distilling SAM 3 Without Concept Labels

**Single-Pass, Single-Decoder Five-Mode Unification via a Frozen Cross-Modal Interface**

---

## What This Project Does

**SAM 3** (`860.1M` params, `3.29 GB`) is a multimodal segmentation model that handles interactive clicks/boxes, open-vocabulary text, and visual exemplars, but it is too slow and memory-heavy for edge devices (`4.22 GB` peak VRAM, `2,333 GMACs`). Meanwhile, compact **SAM 1** students (`47.7M` `EfficientViT-SAM-L1`) are fast (`9.6 ms`) but lack concept grounding and fail on ambiguous single clicks and thin boundaries.

This repository distills SAM 3 into **one compact, self-contained `BF16` model (`219.7 MB`, `106.5M` text-active / `85.7M` exemplar-active / `55.2M` interactive)** trained purely from SAM 3 teacher predictions on `160,870` unlabeled images (zero ground-truth masks and zero proprietary SA-Co concept labels). It runs on **NVIDIA GPUs (`cuda`), Apple Silicon laptops (`mps`), and `cpu`** and unifies **five capabilities** in a single `768²` vision pass and a **single universal `MaskDecoder`**:

1. **Interactive Points** (`predict_points`, with stateful multi-click `mask_input` refinement)
2. **Interactive Bounding Boxes** (`predict_box`, `predict_boxes_batch`)
3. **Open-Vocabulary Text** (`predict_text`: e.g., `"red double decker bus"`, `"person"`)
4. **Zero-Shot 1-Box Visual Exemplars** (`predict_exemplar`: draw 1 box around an example object to segment *all* instances of that visual concept, with zero runtime text-encoder execution)
5. **Emergent `1-Click Find-All`** (`predict_click_find_all`: click 1 object once $\rightarrow$ `MaskDecoder` resolves part-vs.-whole ambiguity into a seed box $\rightarrow$ `geometry_encoder` + DETR + `MaskDecoder` discovers and segments all sibling instances across the scene)

---

## How the Architecture Works

```text
Input Image (768x768 unpadded squash)
  │
  ▼
[1] Locked Shared Vision Pyramid (49.28M: EfficientViT-L1 + GroupNorm FPN)
  │  Produces [288x288, 144x144, 72x72] features in ONE pass (7.1 ms L40S / 181.8 ms M3)
  │  Locked bit-for-bit after Stage 1 -> 0.00% grounding drift!
  │
  ├──► Interactive Embeddings [288², 144², 72²] ──────────────────────────┐
  │                                                                       ▼
  ├──► 72x72 fpn[2] ──► [2] Frozen SAM 3 DETR Proposer (22.23M) ──► [4] Single Universal
  │                         ▲            ▲                          4-Slot MaskDecoder (5.95M)
  │                         │            │                          (Decodes ALL 5 modes!
  │   ┌─────────────────────┘            │                           SAM 3's 2.31M seg_head deleted)
  │   │                                  │
  │   ├── Text Query ──► 1-Stage SVD-192 Text Encoder (29.04M 6L / 47.96M 12L)
  │   └── Box Exemplar ─► geometry_encoder (8.22M) + Exact 1.5 KB "visual" Control Register (0 Text M!)
  │
  └──► 1-Click Find-All: Click ─► MaskDecoder (2.4 ms seed box) ─► geometry_encoder + DETR ─► MaskDecoder (all siblings)
```

### Why Each Design Choice Exists
1. **Why we replaced SAM 1's decoder (`512²`, `64×64`) with SAM 3's `[288², 144², 72²]` pyramid:** Distilling SAM 3 into an unchanged `EfficientViT-SAM-L1` crashes COCO Box AP from `46.2 → 37.4` because a skip-free `64×64` decoder cannot resolve SAM 3's fine spatial hierarchy.
2. **Why the shared vision pyramid is locked after Stage 1:** Unfreezing the trunk during interactive distillation drifts open-vocabulary grounding down by `-6.92%`, while task-specific backbone LoRA breaks single-pass sharing. Locking the `49.28M` pyramid and distilling only the disjoint `5.95M` 4-slot `MaskDecoder` gives `0.00%` drift in one shared vision pass.
3. **Why we deleted SAM 3's `2.31M` `segmentation_head` (Single-Decoder Unification):** SAM 3's `6E/6D` DETR only uses `72×72` `fpn[2]`; `fpn[0,1]` and `segmentation_head` existed only to turn DETR boxes/queries into masks. Routing surviving DETR boxes directly through our single high-resolution `MaskDecoder` deletes `2.39M` redundant parameters, keeps `99.7%` COCO text parity, beats SAM 3 on RefCOCO `cIoU` (`55.7%` vs. `53.3%`), and improves 1-box exemplar union mIoU (`70.9%` vs. `70.0%`).
4. **Why exemplar discovery uses a `1.5 KB` control-token register:** Continuous semantic KD over natural phrases corrupts SAM 3's discrete 3-token `<SOT> visual <EOT>` mode-switch signal (`<EOT>` cosine `-0.06`), dropping non-seed sibling discovery to `11.5%`. Storing SAM 3's exact `3 × 256` (`1.5 KB`) buffer inside the model jumps non-seed discovery by `+34.4` mIoU (`11.5% → 45.9%`) while skipping the text encoder completely (`85.7M` active).

---

## Quickstart: Run the Demo & Benchmarks

> **Prerequisite:** Place the exported standalone checkpoint at `checkpoints/unified_efficientvit_sam3_bf16.pt` (`219.7 MB`) and the upstream `efficientvit` / `sam3` packages under `repos/` (both gitignored).

```bash
pip install -r requirements.txt

# 1. Automated 5-mode verification & latency check (auto-detects cuda / mps / cpu)
python demo.py --self-test

# 2. Launch the 3-tab Gradio Web App (1-Click Find-All, Open-Vocab Text, 1-Box Exemplar)
python demo.py

# 3. Headless CLI inference on an image
python demo.py --image path/to/image.jpg --text "person, backpack, bicycle" --out demo_output.png
```

Python API (`src/predictor.py`):

```python
from src.predictor import UnifiedSAM3Predictor

pred = UnifiedSAM3Predictor.from_pretrained("checkpoints/unified_efficientvit_sam3_bf16.pt")
pred.set_image(rgb_image, compute_grounding=True)

mask_pt, iou, lr = pred.predict_points(pts, lbls, return_logits=True)    # 1. Stateful clicks
mask_bx, iou = pred.predict_box(box_xyxy)                                # 2. Bounding box
text_out = pred.predict_text(["red double decker bus"], threshold=0.35)  # 3. Open-vocab text
ex_out = pred.predict_exemplar(seed_box_xyxy, threshold=0.35)            # 4. 1-Box exemplar
all_out = pred.predict_click_find_all(single_click_xy, threshold=0.35)   # 5. 1-Click Find-All
```

---

## Key Results Summary

### Hardware Footprint (NVIDIA L40S & Apple M3 Laptop)

| Model | Active Params (Text / Int.) | Disk | GMACs (Text / Int.) | Peak VRAM | L40S Latency (Text / Int.) | Apple M3 (`MPS`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SAM 3 Teacher (`1008²`)** | 840.5M / 461.8M *(860.1M tot)* | 3,290 MB | 2,333 / — | 4,224 MB | 75.5 ms / 58.3 ms | *CUDA-only* |
| **SAM-ViT-H (`1024²`)** | — / 641.1M | 2,446 MB | — / 2,982 | 4,270 MB | — / 126.5 ms | — |
| **EfficientViT-SAM-L1 (`512²`)** | — / 47.7M *(no text/exm)* | 182 MB | — / 51 | 348 MB | — / 9.6 ms | — |
| **Ours Single-Decoder (`768²`)** | **106.5M / 55.2M** *(85.7M exm)* | **219.7 MB** | **275 / 136** | **812 MB** | **27.2 ms / 9.1 ms** | **16.0 ms prompt** (`470 MB` RAM) |

### Zero-Shot Accuracy Across All 5 Capabilities

| Benchmark / Task | SAM 3 Teacher (`860M`) | EfficientViT-SAM-L1 (`48M`) | Ours Single-Decoder (`106.5M`) |
| :--- | :---: | :---: | :---: |
| **COCO ViTDet Box AP (`AP_S`)** | **46.9** (29.4) | 46.2 (28.7) *(37.4 naive KD)* | **43.5** (25.6) |
| **COCO 1-Click / Stateful 3-Click mIoU** | **67.1 / 80.8** | 57.0 / 74.1 | **64.7 / 77.7** |
| **HQSeg-44K 1-Click / Stateful 3-Click mIoU** | 56.4 / **84.7** | 58.1 / 79.5 | **66.5 (+10.1)** / **82.7** |
| **Zero-Shot RefCOCO `val` (`mIoU / cIoU`)** | **59.8** / 53.3 | — | **58.5** / **55.7 (+2.4)** |
| **Zero-Shot COCO Text (`τ=.50/.35`) & Unseen** | **66.7** / 100 *(ref)* | — | **56.3 / 57.7** & **61.0** *(66.6 Dual `12L`)* |
| **Zero-Shot LVIS v1 `val2017` (`All / Freq / Rare`)** | **63.4 / 66.3 / 45.3** | — | **44.9 / 49.2 / 17.5** *(`12L`)* |
| **1-Box Exemplar (`All Union / Non-Seed`)** | **74.8 / 54.0** | 67.3 / 1.5 | **70.9 / 45.9** *(`+34.4` vs. `"visual"` KD)* |
| **Emergent `1-Click Find-All` (`Union / Non-Seed`)** | 64.8 / 47.8 *(2 passes)* | 45.8 / 3.5 | **64.6 / 42.6** *(single pass)* |

---

## Repository Map & Visual Notes

- [`demo.py`](demo.py) — Interactive 3-tab Gradio web app, CLI runner, and `--self-test` across `cuda` / `mps` / `cpu`.
- [`results/academic_figs/`](results/academic_figs/) — Figures summarizing what has been done (motivation: [`fig_s_mot_partwhole.pdf`](results/academic_figs/fig_s_mot_partwhole.pdf), [`fig_s_mot_thin.pdf`](results/academic_figs/fig_s_mot_thin.pdf); exemplar & `1-Click Find-All`: [`fig_s_exemplar_find_all.pdf`](results/academic_figs/fig_s_exemplar_find_all.pdf), [`fig_s_control_and_edge.pdf`](results/academic_figs/fig_s_control_and_edge.pdf); Pareto & scaling: [`fig_s_pareto_speed.pdf`](results/academic_figs/fig_s_pareto_speed.pdf), [`fig_s_screening_scaling.pdf`](results/academic_figs/fig_s_screening_scaling.pdf), [`fig_s_ablation.pdf`](results/academic_figs/fig_s_ablation.pdf), [`fig_s_rank_vs_depth.pdf`](results/academic_figs/fig_s_rank_vs_depth.pdf)).
- [`src/`](src/) — Clean active codebase:
  - [`unified_student.py`](src/unified_student.py) & [`predictor.py`](src/predictor.py) — Shared `768²` pyramid, single universal `MaskDecoder`, `1.5 KB` control register, and portable 5-mode `UnifiedSAM3Predictor`.
  - [`train_unified_model.py`](src/train_unified_model.py) — Stage 1 shared pyramid alignment + Stage 2 locked-pyramid pure-`u_T` 4-slot interactive KD.
  - [`train_text_encoder.py`](src/train_text_encoder.py) — 1-stage image-free SVD/looped text distillation and 9-tower scaling suite.
  - [`export_standalone_unified.py`](src/export_standalone_unified.py) — Exports `unified_efficientvit_sam3_bf16.pt` and verifies `<0.05%` 5-mode parity.
  - [`eval_single_decoder_and_tinyml.py`](src/eval_single_decoder_and_tinyml.py) & [`bench_apple_m3_edge.py`](src/bench_apple_m3_edge.py) — Single-decoder, exemplar, `1-Click Find-All`, RefCOCO, LVIS v1, L40S GMACs/VRAM, and Apple M3 edge benchmarks.
  - [`generate_single_purpose_plots_cpu.py`](src/generate_single_purpose_plots_cpu.py) — Regenerates all figures in [`results/academic_figs/`](results/academic_figs/).
- [`cluster_scripts/`](cluster_scripts/) — ORCD Slurm scripts for training, export, and evaluation.
- [`results/`](results/) — Canonical JSON metrics and vector PDF figures.
- [`archive/`](archive/) — Earlier experimental scripts and historical iterations preserved for reference.

```bash
# Regenerate all figures from results/*.json
python src/generate_single_purpose_plots_cpu.py
```
