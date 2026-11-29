# Distilling SAM 3 Without Concept Labels: Single-Pass, Single-Decoder Unification via a Frozen Cross-Modal Interface

**Authors:** Nicole Lipschitz, Arjun Melwani, Harshil Avlani (MIT)

We study whether **one compact single-pass, single-decoder model** at a canonical `768²` resolution (`106.5M` text-active / `85.7M` exemplar-active / `114.7M` 5-mode bundled parameters, `219.7 MB` `BF16`—`8.1×` smaller, `8.5×` fewer GMACs, `5.2×` lower peak VRAM, and `15.0×` smaller on disk than `860.1M` SAM 3) can inherit all of SAM 3's prompt modalities—**interactive clicks, bounding boxes, open-vocabulary text, visual exemplars, and emergent `1-Click Find-All` discovery**—**purely from a frozen SAM 3 teacher** (`160,870` unlabeled images, zero ground-truth mask labels, zero proprietary SA-Co concept annotations, and zero auxiliary resolution adapters).

---

## Quickstart: Interactive 5-Mode Web App & Edge CLI (`CUDA` / Apple Silicon `MPS` / `CPU`)

```bash
pip install -r requirements.txt

# 1. Automated 5-mode verification & latency report (auto-detects cuda / mps / cpu)
python demo.py --self-test

# 2. Launch interactive 3-tab Gradio web app (Clicks, 1-Click Find-All, Open-Vocab Text, 1-Box Exemplar)
python demo.py

# 3. Headless CLI segmentation on any image
python demo.py --image path/to/image.jpg --text "person, backpack, bicycle" --out demo_output.png
```

```python
from src.predictor import UnifiedSAM3Predictor

pred = UnifiedSAM3Predictor.from_pretrained("checkpoints/unified_efficientvit_sam3_bf16.pt")  # cuda / mps / cpu
pred.set_image(rgb_image, compute_grounding=True)                       # single shared 768^2 pass
click_mask, iou, lr = pred.predict_points(pts, lbls, return_logits=True) # 1. Stateful interactive clicks
box_mask, iou = pred.predict_box(box_xyxy)                              # 2. Interactive bounding boxes
text_out = pred.predict_text(["red double decker bus"], threshold=0.35) # 3. Open-vocab text (single MaskDecoder)
ex_out = pred.predict_exemplar(seed_box_xyxy, threshold=0.35)           # 4. 1-box exemplar (1.5 KB ctrl register, 0 text params!)
all_out = pred.predict_click_find_all(single_click_xy, threshold=0.35)  # 5. Emergent 1-Click Find-All sibling discovery!
```

---

## Key Scientific & Architectural Findings

1. **Teacher Ceiling vs. Naive Skip-Free Collapse:** Benchmarking `641.1M` SAM-ViT-H alongside `47.7M` `EfficientViT-SAM-L1` proves single-click part confusion and blurred thin contours originate in the SAM 1 teacher itself. Yet naively distilling SAM 3 into an unchanged `EfficientViT-SAM-L1` (`512²`, skip-free `64×64` decoder) **crashes COCO ViTDet Box AP from `46.2 → 37.4` (`AP_S: 28.7 → 18.0`)** while discarding concept grounding.
2. **True Single-Decoder Unification Around a Frozen Interface (`0.00%` Drift, `-2.39M` Redundant Mask Head Deleted):** Locking one aligned `49.28M` `EfficientViT-L1` + `GroupNorm` `[288², 144², 72²]` pyramid and distilling a disjoint `5.95M` pure-`u_T` 4-slot `MaskDecoder` guarantees `0.00%` grounding drift (vs. `-6.92%` under unfrozen co-training and `15.4%` under head fine-tuning). Deleting SAM 3's `2.31M` `segmentation_head` and `out_p0/out_p1` projections and decoding all DETR concept boxes through our **single high-resolution `MaskDecoder`** achieves `99.7%` COCO text parity (`57.7%` vs. `58.1%`), **exceeds `860M` SAM 3 on zero-shot RefCOCO `val` cumulative IoU (`55.7%` vs. `53.3%`, `58.5%` vs. `59.8%` mIoU)**, and **improves 1-box exemplar union mIoU (`70.9%` vs. `70.0%`)**.
3. **Discrete Control-Token Register (`+34.4` mIoU Exemplar Jump) & Emergent `1-Click Find-All`:** Continuous text distillation corrupts SAM 3's discrete 3-token `"visual"` mode-switch sequence (`<EOT>` cosine `-0.06`), dropping non-seed exemplar discovery to `11.5%`. Storing SAM 3's exact `1.5 KB` (`3 × 256`) control-token register directly inside the model—skipping runtime text-encoder execution completely (`85.7M` active)—**jumps 500-image non-seed sibling discovery by `+34.4` to `+35.8` mIoU (`11.5% → 45.9%` at `τ=0.35`, `5.6% → 41.4%` at `τ=0.50`)**. Composing our two heads bidirectionally yields **`1-Click Find-All`**, discovering all sibling instances across a scene from **1 single click** (`64.6% / 62.8%` union mIoU, `42.6%` non-seed discovery vs. `3.5%` for interactive SAM, matching `860M` two-pass SAM 3 at `τ=0.35`).
4. **Rank × Unique Depth × Looped `6L×2` Scaling Law (`9` Towers, Image-Free):** Rank-`192` vocabulary SVD (`9.58M`, `5.3×` smaller than SAM 3) is completely lossless (`66.4%` unseen mIoU), category nouns stay flat down to `r=64` and `4L` (`22.7M`), `12L` boosts LVIS Rare-category mIoU `+46%` relative over `6L` (`12.0% → 17.5%`), and weight-shared `Looped 6L×2` (`63.7%` vs. unique `12L` `66.4%`) proves compositional modifier binding requires distinct higher-layer parameters rather than recurrent attention hops.

---

## TinyML Efficiency & Zero-Shot Benchmark Summary

### 1. Hardware Footprint Across Server (`NVIDIA L40S`) and Laptop Edge (`Apple M3 MPS`)

| Model | Active Params (Text / Int.) | Disk (`MB`) | GMACs (Text / Int.) | L40S Peak VRAM | L40S Latency (Text / Int.) | Apple M3 `MPS` Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **SAM 3 Teacher (`1008²`)** | 840.5M / 461.8M *(860.1M tot)* | 3,290 MB | 2,332.6 / — | 4,224 MB | 75.5 ms / 58.3 ms | *CUDA-coupled (>3.3 GB)* |
| **SAM-ViT-H (`1024²`)** | — / 641.1M | 2,446 MB | — / 2,982.4 | 4,270 MB | — / 126.5 ms | — |
| **EfficientViT-SAM-L1 (`512²`)** | — / 47.7M *(no text/exemplar)* | 182 MB | — / 50.8 | 348 MB | — / 9.6 ms | — |
| **Ours Single-Decoder (`768²`)** | **106.5M / 55.2M** *(85.7M exm)* | **219.7 MB (`15.0×`)** | **274.9 (`8.5×`) / 135.6 (`22×`)** | **812 MB (`5.2×`)** | **27.2 ms / 9.1 ms** *(2.4 ms prompt)* | **16.0 ms prompt** (`197 ms` int / `409 ms` text, `470 MB` RAM) |

### 2. Zero-Shot Interactive, Open-Vocabulary, Visual Exemplar, and `1-Click Find-All` Accuracy

| Task / Benchmark | SAM 3 Teacher (`860.1M`) | SAM-ViT-H (`641.1M`) | EfficientViT-SAM-L1 (`47.7M`) | Ours Single-Decoder (`106.5M`) |
| :--- | :---: | :---: | :---: | :---: |
| **COCO 2017 Val ViTDet Box AP (`AP_S`)** | **46.9** (29.4) | 46.6 (**30.4**) | 46.2 (28.7) *(37.4 naive KD)* | **43.5** (25.6) |
| **COCO 1-Click / Stateful 3-Click mIoU** | **67.1** / **80.8** | 59.0 / 78.2 | 57.0 / 74.1 | **64.7** (`+7.7`) / **77.7** |
| **HQSeg-44K 1-Click / Stateful 3-Click mIoU** | 56.4 / **84.7** | 53.4 / 83.2 | 58.1 / 79.5 | **66.5 (`+10.1` vs. SAM 3)** / **82.7** |
| **Zero-Shot RefCOCO `val` (`mIoU` / `cIoU`)** | **59.8** / 53.3 | — | — | **58.5** (`97.8%` parity) / **55.7 (`+2.4`)** |
| **Zero-Shot COCO Text (`τ=.50 / .35`) & Unseen** | **66.7** / 100.0 *(ref)* | — | — | **56.3 / 57.7** & **61.0** *(66.6 Dual-Dec `12L`)* |
| **Zero-Shot LVIS v1 `val2017` (`All / Freq / Rare`)** | **63.4 / 66.3 / 45.3** | — | — | **44.9 / 49.2 / 17.5** *(`12L`, `τ=.35`)* |
| **1-Box Exemplar (`All Union / Non-Seed Disc.`)** | **74.8 / 54.0** | — / 0.0 | 67.3 / 1.5 | **70.9 / 45.9** *(`+34.4` vs. distilled `"visual"`)* |
| **Emergent `1-Click Find-All` (`Union / Non-Seed`)** | 64.8 / 47.8 *(2 passes)* | — / 0.0 | 45.8 / 3.5 | **64.6 / 42.6** *(single shared `768²` pass!)* |

---

## Repository Structure & Reproducibility

- [`demo.py`](demo.py): Interactive 3-tab Gradio web app + `--self-test` & CLI inference across all 5 modes (`cuda`, `mps`, `cpu`).
- [`src/predictor.py`](src/predictor.py): Self-contained `StandaloneUnifiedSAM3` & `UnifiedSAM3Predictor` (`1.5 KB` control register, single `MaskDecoder`, macOS/CPU device portability).
- [`src/unified_student.py`](src/unified_student.py), [`src/train_unified_model.py`](src/train_unified_model.py), [`src/train_text_encoder.py`](src/train_text_encoder.py): Shared `[288², 144², 72²]` pyramid, pure-`u_T` 4-slot interactive KD, and 1-stage SVD/looped text distillation.
- [`src/export_standalone_unified.py`](src/export_standalone_unified.py): Exports the `219.7 MB` single-decoder `BF16` checkpoint and verifies `<0.05%` 5-mode parity.
- [`src/eval_single_decoder_and_tinyml.py`](src/eval_single_decoder_and_tinyml.py) & [`src/bench_apple_m3_edge.py`](src/bench_apple_m3_edge.py): Canonical 500-image single-decoder, exemplar, `1-Click Find-All`, LVIS v1, RefCOCO, L40S GMACs/VRAM, and Apple M3 edge benchmarks.
- [`src/generate_single_purpose_plots_cpu.py`](src/generate_single_purpose_plots_cpu.py): Regenerates publication figures from JSONs in [`results/`](results/).

```bash
python src/generate_single_purpose_plots_cpu.py
pdflatex report.tex && bibtex report && pdflatex report.tex && pdflatex report.tex
pdflatex poster.tex && pdflatex poster.tex
```
