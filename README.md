# EfficientViT-SAM3

Distilling [SAM 3](https://arxiv.org/abs/2511.16719) (`860.1M` parameters, `3.29 GB`) into a compact `219.7 MB` `BF16` model (`106.5M` text-active, `85.7M` exemplar-active, `55.2M` interactive) using only unlabeled images and teacher predictions—no ground-truth masks and no SA-Co concept labels.

SAM 1 distillations like `EfficientViT-SAM-L1` (`47.7M`) are fast (`9.6 ms` on an L40S), but they lack concept grounding and inherit SAM 1's single-click part confusion and blurred thin boundaries. Simply swapping SAM 1 for SAM 3 inside `EfficientViT-SAM-L1` (`512²`, skip-free `64×64` decoder) lifts large-object 1-click IoU, yet drops COCO Box AP from `46.2` to `37.4` because a coarse `64×64` decoder cannot preserve SAM 3's `[288², 144², 72²]` spatial hierarchy. Instead, we align a single `768²` `EfficientViT-L1` + `GroupNorm` pyramid to SAM 3's coordinate space, keep SAM 3's `6E/6D` DETR box proposer and `geometry_encoder` frozen, delete its redundant `2.31M` `segmentation_head`, and decode every prompt—clicks, boxes, open-vocabulary text, 1-box visual exemplars, and `1-Click Find-All`—through one universal `MaskDecoder` on CUDA, Apple Silicon (`MPS`), or CPU.

![Part-vs.-whole single-click resolution](docs/figs/fig_s_mot_partwhole.png)

![1-Box Exemplar and 1-Click Find-All](docs/figs/fig_s_exemplar_find_all.png)

## How it works

```text
Image (768x768)
  │
  ▼
Locked Shared Vision Pyramid (49.28M: EfficientViT-L1 + GroupNorm FPN)
  │  Produces [288², 144², 72²] features in one pass (7.1 ms L40S / 181.8 ms M3)
  │
  ├──► Interactive features [288², 144², 72²] ────────────────────────────┐
  │                                                                       ▼
  ├──► 72x72 fpn[2] ──► Frozen SAM 3 DETR (22.23M) ──────────────► Single 4-Slot MaskDecoder (5.95M)
  │                         ▲            ▲                          (all 5 prompt modes;
  │   ┌─────────────────────┘            │                           2.31M seg_head deleted)
  │   │                                  │
  │   ├── Text query ──► 1-stage SVD-192 text tower (29.04M 6L / 47.96M 12L)
  │   └── Box exemplar ─► geometry_encoder (8.22M) + 1.5 KB "visual" register (0 text params)
  │
  └──► 1-Click Find-All: click ─► MaskDecoder (seed box) ─► geometry_encoder + DETR ─► MaskDecoder
```

Stage 1 aligns the `49.28M` vision pyramid to cached `768²` SAM 3 targets using LayerNorm MSE and spatial gradient loss, then locks every shared-pyramid weight. Unfreezing the trunk during interactive training degrades unseen text grounding (`-6.92%`), whereas locking it preserves exact `0.00%` grounding drift while a disjoint `5.95M` 4-slot `MaskDecoder` is distilled purely from SAM 3 logits, teacher IoU scores, and stateful 3-click rollouts.

Because SAM 3's `6E/6D` DETR only reads `72×72` `fpn[2]`—and `fpn[0,1]` plus `segmentation_head` only exist to rasterize DETR queries into masks—we remove `segmentation_head` (`2.31M`) and route surviving DETR boxes through our single `MaskDecoder`. This keeps `99.7%` of COCO text mIoU, improves 1-box exemplar union mIoU (`70.9%` vs. `70.0%`), and beats SAM 3 on zero-shot RefCOCO `cIoU` (`55.7%` vs. `53.3%`).

For visual exemplars, SAM 3 passes the literal 3-token string `"visual"` (`<SOT> visual <EOT>`) as a discrete mode switch. Distilling a compact text tower over natural phrases leaves the `<EOT>` token poorly aligned (`cos = -0.06`), collapsing non-seed sibling discovery to `11.5%`. Storing SAM 3's exact `3 × 256` (`1.5 KB`) `"visual"` buffer inside the checkpoint bypasses the text encoder at runtime (`85.7M` active) and jumps non-seed discovery by `+34.4` mIoU (`11.5% → 45.9%`). Composing `MaskDecoder` and `geometry_encoder` bidirectionally gives `1-Click Find-All`: one foreground click resolves part-vs.-whole ambiguity into a tight seed box (`2.4 ms`), which then queries DETR + `MaskDecoder` to segment all sibling instances in the same `768²` pass.

## Results

![Interactive Pareto frontier](docs/figs/fig_s_pareto_speed.png)

![Exemplar control register and Apple M3 edge latency](docs/figs/fig_s_control_and_edge.png)

**Hardware footprint (`NVIDIA L40S` and `Apple M3` laptop):**

| Model | Active Params (Text / Int.) | Disk | GMACs (Text / Int.) | Peak VRAM | L40S Latency (Text / Int.) | Apple M3 (`MPS`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SAM 3 Teacher (`1008²`) | 840.5M / 461.8M *(860.1M tot)* | 3,290 MB | 2,333 / — | 4,224 MB | 75.5 ms / 58.3 ms | *CUDA-only* |
| SAM-ViT-H (`1024²`) | — / 641.1M | 2,446 MB | — / 2,982 | 4,270 MB | — / 126.5 ms | — |
| EfficientViT-SAM-L1 (`512²`) | — / 47.7M | 182 MB | — / 51 | 348 MB | — / 9.6 ms | — |
| **Ours (`768²`, Single-Decoder)** | **106.5M / 55.2M** *(85.7M exm)* | **219.7 MB** | **275 / 136** | **812 MB** | **27.2 ms / 9.1 ms** | **16.0 ms prompt** (`470 MB` RAM) |

**Zero-shot accuracy across all five modes:**

| Benchmark | SAM 3 Teacher (`860M`) | EfficientViT-SAM-L1 (`48M`) | Ours (`106.5M`) |
| :--- | :---: | :---: | :---: |
| COCO ViTDet Box AP (`AP_S`) | **46.9** (29.4) | 46.2 (28.7) *(37.4 naive KD)* | **43.5** (25.6) |
| COCO 1-Click / Stateful 3-Click mIoU | **67.1 / 80.8** | 57.0 / 74.1 | **64.7 / 77.7** |
| HQSeg-44K 1-Click / Stateful 3-Click mIoU | 56.4 / **84.7** | 58.1 / 79.5 | **66.5 (+10.1)** / **82.7** |
| RefCOCO `val` (`mIoU / cIoU`) | **59.8** / 53.3 | — | **58.5** / **55.7 (+2.4)** |
| COCO Text (`τ=.50/.35`) & Unseen | **66.7** / 100 *(ref)* | — | **56.3 / 57.7** & **61.0** *(66.6 Dual `12L`)* |
| LVIS v1 `val2017` (`All / Freq / Rare`) | **63.4 / 66.3 / 45.3** | — | **44.9 / 49.2 / 17.5** *(`12L`)* |
| 1-Box Exemplar (`All Union / Non-Seed`) | **74.8 / 54.0** | 67.3 / 1.5 | **70.9 / 45.9** *(`+34.4` vs. `"visual"` KD)* |
| `1-Click Find-All` (`Union / Non-Seed`) | 64.8 / 47.8 *(2 passes)* | 45.8 / 3.5 | **64.6 / 42.6** *(single pass)* |

## Usage

Place the exported checkpoint at `checkpoints/unified_efficientvit_sam3_bf16.pt` and the upstream `efficientvit` and `sam3` repositories under `repos/` (both gitignored).

```bash
pip install -r requirements.txt

python demo.py --self-test                                    # Verify all 5 modes & latency (cuda/mps/cpu)
python demo.py                                                # Launch 3-tab Gradio web UI
python demo.py --image img.jpg --text "person, bicycle"       # Headless CLI output -> demo_output.png
```

```python
from src.predictor import UnifiedSAM3Predictor

pred = UnifiedSAM3Predictor.from_pretrained("checkpoints/unified_efficientvit_sam3_bf16.pt")
pred.set_image(rgb_image, compute_grounding=True)

mask_pt, iou, lr = pred.predict_points(pts, lbls, return_logits=True)
mask_bx, iou = pred.predict_box(box_xyxy)
text_out = pred.predict_text(["red double decker bus"], threshold=0.35)
ex_out = pred.predict_exemplar(seed_box_xyxy, threshold=0.35)
all_out = pred.predict_click_find_all(single_click_xy, threshold=0.35)
```

## Repository

- [`demo.py`](demo.py) — Gradio web demo, CLI runner, and `--self-test`.
- [`src/`](src/) — Active model, training, export, evaluation, and plotting scripts (`unified_student.py`, `predictor.py`, `models_wrapper.py`, `train_unified_model.py`, `train_text_encoder.py`, `export_standalone_unified.py`, `eval_suite.py`, `eval_single_decoder_and_tinyml.py`, `bench_apple_m3_edge.py`, `generate_single_purpose_plots_cpu.py`, `datasets_zip.py`, `metrics.py`).
- [`cluster_scripts/`](cluster_scripts/) — Slurm scripts for setup, training, and evaluation on ORCD.
- [`results/`](results/) — Saved benchmark JSONs and PDF figures in [`results/academic_figs/`](results/academic_figs/).
- [`archive/`](archive/) — Earlier experimental scripts, figures, and training logs.
