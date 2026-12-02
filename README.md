# EfficientViT-SAM3

Distilling [SAM 3](https://arxiv.org/abs/2511.16719)'s unified image-level capabilities (`860.1M` parameters, `3.29 GB`) into a compact research model (`138.05M` parameters, `264 MB` `BF16`, `6.23×` parameter compression) that supports all five prompt modes—clicks, boxes, open-vocabulary text, 1-box visual exemplars, and `1-Click Find-All`—on CUDA, Apple Silicon (`MPS`), or CPU.

![Part-vs.-whole single-click resolution](docs/figs/fig_s_mot_partwhole.png)

![1-Box Exemplar and 1-Click Find-All](docs/figs/fig_s_exemplar_find_all.png)

## Architecture (`EfficientViTSAM3Model`)

Implemented in [`src/v2_model.py`](src/v2_model.py):

```text
Input RGB ──► Aspect-Preserving 896×896 Letterbox (shared by teacher & student)
                │
                ▼
      EfficientViT-L1 Backbone + NativeSharedFPNNeck (`[224², 112², 56²]`, stride-2 s0_edge skip)
        ├── fpn2 (56×56, 256-d) ──► Frozen SAM 3 6E/6D DETR + SequenceGeometryEncoder
        │                              ▲                         │
        │   ┌──────────────────────────┤                         │ boxes + hs[-1] + F_fused
        │   │                          │                         ▼
        │   ├── Text ──► 12L SVD-192 Text Tower       project_queries(hs) + query_spatial_gate
        │   └── Exemplar box ──► geometry_encoder                │
        │                        + "visual" text tokens          ▼
        └── emb2 (56×56) + hr1 (112×112) + hr0 (224×224) ──► Single 4-Slot MaskDecoder (224×224)
                                                               (clicks, boxes, text, exemplar,
                                                                and 1-Click Find-All)
```

- **Aspect-preserving `896²` letterbox & native `[224², 112², 56²]` pyramid:** Avoids stretching aspect ratios or upsampling features to `72×72`, cutting DETR encoder self-attention pairwise interactions by `2.73×` (`3,136²` vs. `5,184²`) while injecting a stride-2 `448² → 224²` `s0_edge` boundary skip for fine-structure masks.
- **Standalone BPE tokenizer & baked-in `"visual"` control tokens:** Builds SAM 3's BPE tokenizer directly from vocab assets (zero `sam3.pt` runtime dependency) and distills SAM 3's `"visual"` and `""` control prompts directly into the `12L` SVD-192 text tower (`cos = 0.99999`).
- **Query + instance-spatial fusion conditioning:** Concept masks condition SAM's single `MaskDecoder` via SAM 3 `concat_points` box encoding, nonlinear `project_queries(hs)`, and per-channel `fusion_gate` + instance-specific `query_spatial_gate` (`q_k · F_fused`), while interactive mode uses `emb2` + `[hr0, hr1]` directly.

## Multi-Stage Distillation Pipeline

1. **Stage 1 — Balanced image-free text KD ([`src/v2_train_text.py`](src/v2_train_text.py)):** Distills SAM 3 `VETextEncoder` across `498,741` leak-free phrases (`9,127` LVIS tail nouns/synonyms/attributes oversampled `3×`, caption/referring phrases, plus `"visual"` and `""`) into the `12L` SVD-192 tower.
2. **Stage 2A — Batched vision-pyramid KD ([`src/v2_train_vision_detr.py`](src/v2_train_vision_detr.py)):** Aligns `EfficientViT-L1 + NativeSharedFPNNeck` (`fpn2`, `emb2`, `hr1`, `hr0`) at `bs=4` across `12,000` letterboxed `train2017` images using LayerNorm MSE + `0.25×` raw MSE + `0.5×` spatial gradient loss.
3. **Stage 2B — Factorized functional grounding + intermediate fusion KD ([`src/v2_train_stage2b_functional.py`](src/v2_train_stage2b_functional.py)):** Backpropagates through the frozen SAM 3 `6E/6D` DETR and `SequenceGeometryEncoder` for `10,000` steps (`train2017` categories, caption-matched LVIS tail positives, compositional attribute/material/part phrases, sibling hard negatives, and 1-box `"visual"` exemplars), combining SAM 3's decoupled `L_pres + w_T L_obj` loss with dense `F_fused` encoder KD (`0.35×`).
4. **Stage 3 — Locked-trunk unified `MaskDecoder` distillation ([`src/v2_train_mask_decoder.py`](src/v2_train_mask_decoder.py)):** Freezes `image_encoder`, `encode_fpn2`, DETR, and `text_encoder` (`0.00%` grounding drift) and trains `encode_interactive`, `PromptEncoder`, `MaskDecoder`, and query/fusion adapters for `8,000` updates using boundary-aware valid-region mask KD, text + exemplar query/spatial conditioning, and 3-click distance-transform corrective rollouts on `train2017` + leak-free `HQSeg-Train` (`DIS-TR` / `HRSOD` / `ThinObject5K-train`).

## Protocol-Matched Results

All comparisons below use the exact same held-out splits, RNG seeds, `InteractiveClicker` (`cv2.distanceTransform`), two-step unpadding, and mask-level evaluators ([`src/v2_eval_and_export.py`](src/v2_eval_and_export.py); JSONs in [`eval_efficientvit_sam3.json`](results/eval_efficientvit_sam3.json), [`eval_v2_0_matched.json`](results/eval_v2_0_matched.json), [`eval_saco_gold.json`](results/eval_saco_gold.json), and [`scaling_grounding.json`](results/scaling_grounding.json)):

### 1. Interactive, Open-Vocabulary, Exemplar & Referring Benchmarks

| Held-Out Benchmark | `SAM 3` Teacher (`860.1M`) | `v1` (`768²`, `127M`) | `v2.0` Matched (`896²`, `137.8M`) | **`EfficientViT-SAM3` (`896²`, `138.0M`)** |
| :--- | :---: | :---: | :---: | :---: |
| **COCO `1-Click / 2-Click / 3-Click` mIoU** (`7,117` inst.) | `64.08` / — / `81.14` | `54.02` / — / `72.62` | `55.51` / `60.66` / `64.47` | **`58.26` / `68.52` / `73.15`** |
| **HQSeg `COIFT` (`1-Click / 3-Click / Box`)** | `82.65` / `88.90` / `90.29` | `82.12` / `87.31` / `89.38` | `80.23` / `87.15` / `90.59` | **`84.61` / `90.55` / `91.70`** |
| **HQSeg `ThinObject5K-TE` (`1-Click / 3-Click / Box`)** | `69.29` / `84.85` / `86.44` | `59.46` / `78.51` / `85.11` | `54.48` / `69.21` / `70.08` | **`61.33` / `87.63` / `78.14`** |
| **HQSeg `DIS-VD` (`1-Click / 3-Click / Box`)** | `46.72` / `64.45` / `65.87` | `36.46` / `56.67` / `66.18` | `31.76` / `43.05` / `58.71` | **`34.21` / `65.05` / `60.91`** |
| **`HQSeg MacroAvg` (`1-Click / 3-Click / 3-Click BIoU`)** | `66.22` / `79.40` / `70.11` | `59.35` / `74.16` / `62.66` | `55.49` / `66.47` / `56.48` | **`60.05` / `81.08` / `70.72`** |
| **COCO-500 Concept `det AP` (`>0.25` / `ranked top-100`)** | `58.95` / — | `12.64` / — | `18.05` / `18.19` | **`25.01` / `26.08`** (`AP50 35.80`) |
| **COCO-500 Concept `seg AP` (`>0.25` / `ranked top-100`)** | `50.45` / — | `11.12` / — | `16.43` / `16.57` | **`21.92` / `22.81`** (`AP50 34.20`) |
| **COCO-500 `1-Box Exemplar` Union mIoU (`t=0.50 / 0.35`)** | `74.47` / — | `66.15` / — | `65.45` / `59.48` | **`66.16` / `60.70`** |
| **COCO-500 `1-Click Find-All` Union mIoU (`t=0.50 / 0.35`)** | `69.47` / — | `51.74` / — | `56.32` / `52.45` | **`57.28` / `53.27`** |
| **LVIS v1 `300`-Img Mask Union (`Rare / Common / Freq`, `t=0.35`)** | `45.3` / — / `66.3` | `17.50` / `13.80` / `49.20` | `13.11` / `13.82` / `34.52` | **`18.05` / `15.05` / `32.88`** |
| **RefCOCO `val` `500`-Ref Mask (`mIoU / cIoU / Pr@50`)** | `59.8` / — / — | `58.5` / `55.7` / — | `50.54` / `45.34` / `55.40` | **`51.73` / `45.94` / `56.60`** |

### 2. Official SA-Co/Gold Evaluation (`CGF1Evaluator`, `tau* = 0.30` Selected on Disjoint `sa1b_dev`)

| SA-Co/Gold Split | `v2.0` (`t=0.50` / `tau*=0.30`) | **`EfficientViT-SAM3` (`t=0.50` / `tau*=0.30`)** | Gain at `tau*=0.30` |
| :--- | :---: | :---: | :---: |
| **`sa1b_test`** (`200` imgs, `2,442` pairs) `cgF1` / `IL_MCC` | `10.13` (`39.22`) / `12.99` (`47.56`) | **`11.40` (`44.49`) / `15.83` (`51.58`)** | **`+2.84 cgF1` (`+21.9%` rel), `+4.02 MCC`** |
| **`attributes_test`** (`200` imgs, `769` pairs) `cgF1` / `IL_MCC` | `11.46` (`32.23`) / `11.76` (`31.47`) | **`16.04` (`36.93`) / `21.92` (`41.97`)** | **`+10.16 cgF1` (`+86.4%` rel), `+10.50 MCC`** |
| **`metaclip_test`** (`150` imgs, `8,466` pairs) `cgF1` / `IL_MCC` | `9.89` (`34.17`) / `11.76` (`38.27`) | **`9.11` (`32.73`) / `12.02` (`37.59`)** | **`+0.26 cgF1` (`pos_macro_F1: 44.49 → 48.83`)** |

### 3. Hardware Footprint & On-Device Edge Latency

| Model | Params / Checkpoint (`BF16`) | `Tesla V100` (`Vision / Int. / Text`) | `Apple M3` (`MPS` / `547.9 MB` Metal) |
| :--- | :---: | :---: | :---: |
| `SAM 3` Teacher (`1008²`) | `860.1M` / `3,290 MB` | `792.9 ms` / `802.5 ms` / `977.9 ms` | *CUDA-only* |
| **`EfficientViT-SAM3` (`896²`)** | **`138.05M` / `264 MB`** (`6.23×` / `12.5×` smaller) | **`48.17 ms` / `53.60 ms` / `129.24 ms`** (`16.5×` / `15.0×` / `7.6×` faster) | **`201.3 ms` vis / `12.6 ms` 1-click / `163.1 ms` text** |

## Usage

```bash
pip install -r requirements.txt
```

```python
from src.v2_model import EfficientViTSAM3Predictor

pred = EfficientViTSAM3Predictor.from_pretrained("checkpoints/efficientvit_sam3.pt")
pred.set_image(rgb_image)

mask_pt, iou, low_res = pred.predict_points(pts, lbls)
mask_bx, iou = pred.predict_box(box_xyxy)
text_out = pred.predict_text(["brown leather handbag"], threshold=0.35)
ex_out = pred.predict_exemplar(seed_box_xyxy, threshold=0.35)
all_out = pred.predict_click_find_all(single_click_xy, threshold=0.35)
```

## Repository Structure

- [`src/v2_model.py`](src/v2_model.py) — Canonical `EfficientViTSAM3Model`, `NativeSharedFPNNeck`, `load_efficientvit_sam3`, and `EfficientViTSAM3Predictor`.
- [`src/v2_train_text.py`](src/v2_train_text.py), [`src/v2_train_vision_detr.py`](src/v2_train_vision_detr.py), [`src/v2_train_stage2b_functional.py`](src/v2_train_stage2b_functional.py), [`src/v2_train_mask_decoder.py`](src/v2_train_mask_decoder.py) — Multi-stage distillation scripts (Stages 1, 2A, 2B, 3).
- [`src/v2_eval_and_export.py`](src/v2_eval_and_export.py), [`src/v2_eval_scaling_ckpt.py`](src/v2_eval_scaling_ckpt.py), [`src/v2_diag_rec_vs_loc.py`](src/v2_diag_rec_vs_loc.py), [`src/bench_apple_m3_edge.py`](src/bench_apple_m3_edge.py) — Protocol-matched evaluation suite, disjoint `val_dev` scaling evaluator, recognition-vs-localization diagnostics, and Apple Silicon edge profiler.
- [`results/`](results/) — Benchmark JSONs (`eval_efficientvit_sam3.json`, `eval_saco_gold.json`, `eval_v2_0_matched.json`, `scaling_grounding.json`, `eval_edge_apple_silicon.json`, plus preserved `v1` and `v2.0` artifacts).
