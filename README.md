# EfficientViT-SAM3

Distilling [SAM 3](https://arxiv.org/abs/2511.16719)'s image-level capabilities (`860.1M` parameters, `3.29 GB`) into a compact unified model (`v2`: `264 MB` `BF16`, `137.8M` params; `v1`: `219.7 MB` `BF16`, `106.5M` text-active / `55.2M` interactive) using only unlabeled images and teacher predictions—no ground-truth masks and no SA-Co concept labels.

SAM 1 distillations like `EfficientViT-SAM-L1` (`47.7M`) are fast (`9.6 ms` on an L40S), but they lack open-vocabulary concept grounding and inherit SAM 1's single-click part confusion and blurred thin boundaries. Simply swapping SAM 1 for SAM 3 inside `EfficientViT-SAM-L1` (`512²`, skip-free `64×64` decoder) lifts large-object 1-click IoU, yet drops COCO Box AP from `46.2` to `37.4` because a coarse `64×64` decoder cannot preserve SAM 3's spatial hierarchy. Instead, we align a single `EfficientViT-L1` + `GroupNorm` pyramid to SAM 3, retain SAM 3's pretrained `6E/6D` DETR grounding machinery, delete its redundant `2.31M` `segmentation_head`, and decode all five prompt modes—clicks, boxes, open-vocabulary text, 1-box visual exemplars, and `1-Click Find-All`—through one universal `MaskDecoder` on CUDA, Apple Silicon (`MPS`), or CPU.

![Part-vs.-whole single-click resolution](docs/figs/fig_s_mot_partwhole.png)

![1-Box Exemplar and 1-Click Find-All](docs/figs/fig_s_exemplar_find_all.png)

## Architecture (`v2` vs. `v1`)

Our initial **`v1`** model (`768²` stretched input) upsampled `EfficientViT-L1` features to SAM 3's `72×72` grid, bolted on a `1.5 KB` `"visual"` register buffer for exemplar prompts, and decoded concept masks from DETR boxes alone. **`v2`** removes all four compromises cleanly in [`src/v2_model.py`](src/v2_model.py):

```text
Input RGB ──► Aspect-Preserving 896×896 Letterbox (shared by teacher & student)
                │
                ▼
      EfficientViT-L1 Backbone + NativeSharedFPNNeck (`[224², 112², 56²]`)
        ├── fpn2 (56×56, 256-d) ──► Frozen SAM 3 6E/6D DETR + geometry_encoder
        │                              ▲                         │
        │   ┌──────────────────────────┤                         │ boxes + hs[-1] + F_fused
        │   │                          │                         ▼
        │   ├── Text ──► 12L SVD-192 Text Tower          query_to_mask_proj + γ·W_f(F_fused)
        │   └── Exemplar box ──► geometry_encoder                │
        │                        + "visual" text tokens          ▼
        └── emb2 (56×56) + hr1 (112×112) + hr0 (224×224) ──► Single 4-Slot MaskDecoder (224×224)
                                                               (clicks, boxes, text, exemplar,
                                                                and 1-Click Find-All)
```

- **Aspect-preserving `896²` letterbox & native `[224², 112², 56²]` pyramid:** Removes artificial upsampling to `72×72` and the 3-conv `sam_emb2` adapter (`stage1=224²`, `stage2=112²`, `stage3=56²`), cutting DETR self-attention pairwise interactions by `2.73×` (`3,136²` vs. `5,184²`).
- **Baked-in `"visual"` control tokens:** Distilling SAM 3's exact `"visual"` and `""` control prompts directly into the `12L` SVD-192 text tower achieves `cos = [0.99994, 0.99999, 0.99999]` and `0.5%` relative L2 error, eliminating v1's special `1.5 KB` runtime register.
- **Query + dense fusion conditioning (`F_mask = emb2 + γ·W_f(F_fused)`):** Concept masks receive both the projected DETR object query (`query_to_mask_proj`) and a zero-initialized gated `1×1` residual (`65K` params) from the prompt-fused encoder map (`F_fused`), while interactive mode uses `emb2` directly.

## Distillation scheme (`v2`)

Every stage uses only SAM 3 teacher predictions (zero ground-truth masks, boxes, or SA-Co labels):

1. **Stage 1 — Balanced image-free text KD ([`src/v2_train_text.py`](src/v2_train_text.py)):** Caches SAM 3 `VETextEncoder` embeddings for `498,741` leak-free phrases (`9,127` LVIS tail nouns/synonyms/attributes oversampled `3×`, `490,873` COCO/RefCOCO/caption phrases, plus `"visual"` and `""`) and distills the `12L` rank-192 SVD OpenCLIP tower with norm-preserving cosine + MSE + InfoNCE (`0.15×`) and `0.5×` explicit control-token alignment (`loss = 0.6923`).
2. **Stage 2A — Batched vision-pyramid KD ([`src/v2_train_vision_detr.py`](src/v2_train_vision_detr.py)):** Aligns `EfficientViT-L1` + `NativeSharedFPNNeck` (`fpn2`, `emb2`, `hr1`, `hr0`) across `12,000` letterboxed images (`bs=4`) with DETR frozen, using LayerNorm MSE + `0.25×` raw MSE (pinning magnitude/offset) + `0.5×` spatial gradient loss, `0.2×` padding downweighting, and SAM 3's `no_mem_embed` added to the `emb2` target (`feat_loss: 5.47 → 2.43`).
3. **Stage 2B — Frozen-head functional grounding KD + hard negatives ([`src/v2_train_stage2b_functional.py`](src/v2_train_stage2b_functional.py)):** Keeps SAM 3's `6E/6D` DETR and text tower frozen in `.eval()` and backpropagates *through* the frozen DETR into `image_encoder + neck` for `2,500` steps using positive concepts, color-perturbed hard negatives, and absent classes—supervising presence BCE, sum-normalized focal scores, Hungarian L1+GIoU boxes, matched query MSE, and a `0.5×` feature anchor (`pos_p = 0.580` vs. `neg_p = 0.099`).
4. **Stage 3 — Locked-pyramid single-decoder mask KD ([`src/v2_train_mask_decoder.py`](src/v2_train_mask_decoder.py)):** Locks `image_encoder`, `fpn2`, DETR, and `text_encoder` in `.eval()` (`0.00%` grounding drift, frozen BatchNorms) and trains `int_proj`, `hr1`, `hr0`, `PromptEncoder`, `MaskDecoder`, `query_to_mask_proj`, and `fusion_to_mask` for `6,000` updates—amortizing each teacher image pass across up to 4 concept masks and 4 interactive prompts (points + stateful `mask_input` + boxes) with BCE + Dice + IoU MSE + `0.25×` `sam2_backbone_out` anchor (`loss = 1.1657`).

## Results

![Interactive Pareto frontier](docs/figs/fig_s_pareto_speed.png)

![Exemplar control register and Apple M3 edge latency](docs/figs/fig_s_control_and_edge.png)

**Controlled `A / B / D` swap diagnostic (`100` COCO `val2017` imgs, [`diag_v2_swaps_abd.json`](results/diag_v2_swaps_abd.json)):**

| Configuration | `pos_mIoU` | `pos_recall@50` | `pos_pres` | `neg_fp@0.35` | `neg_pres` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A (`72²` default stretch + Teacher Text)** | `78.13%` | `85.41%` | `0.930` | `1.67%` | `0.025` |
| **A_lb (`72²` letterbox + Teacher Text)** | **`78.64%`** | **`86.27%`** | **`0.954`** | `2.00%` | `0.036` |
| **B (`56²` resized teacher + Teacher Text)** | `74.44%` | `81.97%` | `0.917` | `2.00%` | `0.026` |
| **D (`56²` resized teacher + Student `12L` Text)** | **`74.14%`** | **`82.83%`** | `0.912` | **`2.00%`** | **`0.027`** |

**`v1` → `v2` progression ([`eval_v2_896.json`](results/eval_v2_896.json), [`eval_v2_4e3d_ablation.json`](results/eval_v2_4e3d_ablation.json), [`eval_single_decoder_and_tinyml.json`](results/eval_single_decoder_and_tinyml.json)):**

| Metric | SAM 3 Teacher (`860M`) | `v1` (`768²`, `72²` grid) | `v2` (`4E/3D` ablation) | **`v2` (`896²`, `56²` grid, Stage 2B + `F_fused`)** |
| :--- | :---: | :---: | :---: | :---: |
| Interactive COCO `1-Click / 3-Click / Box` mIoU | **67.1 / 80.8** / — | **64.7 / 77.7** / — | 51.5 / 57.4 / 70.2 | **62.5 / 68.1 / 77.6** |
| COCO Concept `det AP` / `seg AP` *(all 80 cats)* | — | — | 0.15 / 0.85 | **18.05** (`AP_S 11.4`) / **16.35** |
| 1-Box Exemplar Union mIoU | **74.8** | **70.9** *(1.5 KB reg)* | 23.7 | **69.7** *(0 runtime register)* |
| `1-Click Find-All` Union mIoU | **64.8** *(2 passes)* | **64.6** | 22.7 | **61.7** *(single pass)* |
| RefCOCO `val` mIoU | **59.8** | **58.5** (`55.7` cIoU) | 19.9 | **57.2** *(300 exprs)* |
| LVIS v1 (`Rare / Common / Freq`) | **45.3** / — / **66.3** | **17.5** / — / 49.2 *(mIoU)* | 1.2 / 12.0 / 18.9 | **14.4 / 48.4 / 63.7** *(top-box)* |
| HQSeg-44K `1-Click / 3-Click` mIoU | 56.4 / **84.7** | **66.5 / 82.7** | — | — |

**Hardware footprint & latency:**

| Model | Params / Disk (`BF16`) | GPU Latency (Text / Int.) | Apple M3 (`MPS`) |
| :--- | :---: | :---: | :---: |
| SAM 3 Teacher (`1008²`) | `860.1M` / `3,290 MB` | `75.5 ms` / `58.3 ms` *(L40S)* | *CUDA-only* |
| EfficientViT-SAM-L1 (`512²`) | `47.7M` / `182 MB` | — / `9.6 ms` *(L40S)* | — |
| `v1` (`768²` Single-Decoder) | `106.5M` *(55.2M int)* / `219.7 MB` | `27.2 ms` / `9.1 ms` *(L40S)* | `181.8 ms` vis / `16.0 ms` prompt (`470 MB` RAM) |
| **`v2` (`896²` Native `56²`)** | **`137.8M` / `264 MB`** | `127.7 ms` / `53.2 ms` *(V100; `5.2 ms` dec)* | **`211.7 ms` vis / `17.0 ms` prompt (`217 MB` RSS)** |

*Many-object `MaskDecoder` scaling on V100 (`v2`):* `K=1`: `5.4 ms`, `K=5`: `8.7 ms`, `K=10`: `13.7 ms`, `K=25`: `29.2 ms`, `K=50`: `54.1 ms`, `K=100`: `103.8 ms` (`~1.0 ms` per additional instance).

## Usage

Installing `requirements.txt` pulls `efficientvit` and `sam3`, and `from_pretrained(...)` automatically downloads the hosted checkpoint from GitHub Releases ([`v2.0`](https://github.com/HAvlani/sam3-efficientvit-distillation/releases/tag/v2.0) / [`v1.0`](https://github.com/HAvlani/sam3-efficientvit-distillation/releases/tag/v1.0)) on first run.

```bash
pip install -r requirements.txt
```

**Run `v2` (`896²` letterbox, native `56×56`, query+fusion `MaskDecoder`):**

```python
from src.v2_model import UnifiedV2Predictor

pred = UnifiedV2Predictor.from_pretrained()  # Auto-downloads v2.0 (264 MB)
pred.set_image(rgb_image)

mask_pt, iou, lr = pred.predict_points(pts, lbls)
mask_bx, iou = pred.predict_box(box_xyxy)
text_out = pred.predict_text(["red double decker bus"], threshold=0.35)
ex_out = pred.predict_exemplar(seed_box_xyxy, threshold=0.35)
all_out = pred.predict_click_find_all(single_click_xy, threshold=0.35)
```

**Run `v1` interactive web demo & CLI:**

```bash
python demo.py --self-test                                    # Verify all 5 modes & latency (cuda/mps/cpu)
python demo.py                                                # Launch 3-tab Gradio web UI
python demo.py --image img.jpg --text "person, bicycle"       # Headless CLI output -> demo_output.png
```

## Repository

- [`src/v2_model.py`](src/v2_model.py) — `UnifiedV2Model`, `NativeSharedFPNNeck`, `letterbox_rgb`, and self-contained `UnifiedV2Predictor`.
- [`src/v2_train_text.py`](src/v2_train_text.py), [`src/v2_train_vision_detr.py`](src/v2_train_vision_detr.py), [`src/v2_train_stage2b_functional.py`](src/v2_train_stage2b_functional.py), [`src/v2_train_mask_decoder.py`](src/v2_train_mask_decoder.py) — Full 3-stage `v2` zero-label distillation pipeline (Stages 1, 2A, 2B, 3).
- [`src/v2_eval_and_export.py`](src/v2_eval_and_export.py) & [`src/v2_diag_swaps.py`](src/v2_diag_swaps.py) — `v2` benchmark suite, many-object latency profiler, and `A / B / D` swap diagnostic.
- [`demo.py`](demo.py) & [`src/predictor.py`](src/predictor.py) — `v1` Gradio demo, CLI runner, and `UnifiedSAM3Predictor`.
- [`cluster_scripts/`](cluster_scripts/) — Slurm scripts for SuperCloud (`supercloud_v2_*.sbatch`) and ORCD (`orcd_v2_*.sbatch`, `run_*.sbatch`).
- [`results/`](results/) — Preserved `v1` and `v2` benchmark JSONs (`eval_v2_896.json`, `eval_v2_4e3d_ablation.json`, `diag_v2_swaps_abd.json`, `eval_single_decoder_and_tinyml.json`, etc.) and PDF figures in [`results/academic_figs/`](results/academic_figs/).
- [`archive/`](archive/) — Earlier experimental scripts, figures, and training logs.
