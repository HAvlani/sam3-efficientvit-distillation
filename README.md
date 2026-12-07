# Distilling SAM 3 into EfficientViT-SAM3

This project distills [SAM 3](https://arxiv.org/abs/2511.16719) (860.1M parameters, 3.29 GB, CUDA-only) into a unified, portable student family — led by our **`EfficientViT-SAM3-136M`** flagship (`136.2M`, `261 MB` BF16, `1024x1024` / `896x896`, `dual_global` FPN), alongside **`EfficientViT-SAM3-112M`** (`215 MB`, `896x896`) and **`EfficientViT-SAM3-Turbo-104M`** (`200 MB`, `896x896`, `3E/3D` + 1-stage `PixelDecoder`) — using only unlabeled images (`166,705` RGB `.jpg`s) and SAM 3's own predictions, with zero human masks, captions, or class labels. Every checkpoint supports all five image-level SAM 3 prompt modes: clicks, boxes, open-vocabulary text, 1-box visual exemplars, and 1-Click Find-All. On a single Tesla V100 in FP16 with equal Conv+BN fusion (`results/bench_equal_v100_final.json`), **`136M` @ `1024²`** achieves **10.5x faster** clicks (`27.7 ms` vs. `289.2 ms`) and **4.8x faster** text (`73.2 ms` vs. `348.0 ms`), **`136M` @ `896²`** reaches **12.5x faster** clicks (`23.1 ms`), **6.1x faster** 1-prompt text (`57.5 ms`), and **4.9x faster** 4-prompt text (`92.3 ms`, **1.70x faster** than external `EfficientSAM3 EV-M` `157.1 ms`), while **`104M Turbo`** hits **9.7x faster** 1-prompt text (`35.9 ms`) and **3.09x faster** 4-prompt text (`50.9 ms`) at `881 MB` VRAM while running cleanly on CUDA, Apple Silicon (MPS), and CPU.

---

## Key Design Choices

- **Label-free functional distillation instead of supervised SA-Co/SA-1B fine-tuning:** Existing SAM 3 distillations such as `EfficientSAM3` rely on supervised Stage-3 fine-tuning over labeled SA-Co or SA-1B masks because feature MSE alone leaves DETR uncalibrated. Similarly, `EfficientViT-SAM` trains on SA-1B masks. Here, we keep SAM 3's 6E/6D DETR frozen and backpropagate box, presence, and mask distillation losses through it into the student's vision backbone and mask head using unlabeled RGB images and embedding-space hard negatives.
- **Multi-scale high-resolution skips and a parallel O(1) concept mask head:** SAM-1 `EfficientViT-SAM-L1` uses a skip-free 64x64 neck and supports only clicks and boxes, trailing our multi-scale FPN student on fine-boundary `HQSeg-44K` 3-click masks (79.5 vs. 81.2 mIoU). On the other hand, routing DETR queries one by one into SAM's interactive `MaskDecoder` (`Single-Dec SAM3`) scales linearly with the number of objects (65.7 ms at K=100 on V100 FP16), and a larger pure-CNN student (`ConvNeXt-SAM3`, 186M) trails by 12.4 COCO det AP and 9.1 non-seed exemplar mIoU. Combining `EfficientViT-L1`'s linear global attention with 256x256, 128x128, and 64x64 FPN skips and SAM 3's native O(1) dot-product mask head (6.6 ms for 1 to 100 objects on V100 FP16) avoids all three failure modes.
- **Native SVD text compression instead of an external CLIP swap:** Rather than replacing SAM 3's 354M text encoder with an external `MobileCLIP` tower (42.5M to 123.8M in `SAM3-LiteText`), we compress SAM 3's own BPE text tower into a 37.8M 12-layer rank-192 SVD encoder. Freezing the orthogonal 49,408-token SVD vocabulary basis preserves unseen-word geometry, and distilling SAM 3's `"visual"` control token into the same tower enables text, 1-box exemplars, and 1-Click Find-All in one checkpoint.

---

## Architecture

We compress the two heavy encoders in SAM 3: the 461.8M quadratic ViT-H vision backbone becomes a 51.1M `EfficientViT-L1` plus multi-scale FPN (9.0x smaller), and the 354.0M 24-layer OpenCLIP text encoder becomes a 37.8M 12-layer SVD-192 BPE encoder (9.4x smaller). SAM 3's downstream 6E/6D Vision-Language DETR, O(1) `UniversalSegmentationHead`, and 4-slot `MaskDecoder` remain intact. Vector PDF versions of all figures are stored alongside the PNGs in `docs/figs/` for poster use.

![EfficientViT-SAM3 Architecture](docs/figs/fig_architecture.png)

| Component | SAM 3 Teacher (860.1M) | **EfficientViT-SAM3 (136.2M)** | Size Ratio |
| :--- | :---: | :---: | :---: |
| Vision Backbone + Neck (1024x1024) | ViT-H + FPN (461.8M) | EfficientViT-L1 (38.0M) + Dual-Global FPN (13.2M) | **9.0x smaller** |
| Text Encoder (49,408 BPE) | 24L OpenCLIP (354.0M) | 12L Rank-192 SVD BPE (37.8M, native `"visual"`) | **9.4x smaller** |
| Grounding & Mask Heads | 6E/6D DETR + O(1) SegHead + MaskDecoder (44.3M) | Exact SAM 3 Heads (47.1M) | Preserved |
| **Total Parameters / Disk (BF16)** | **860.1M / 3,290 MB** | **136.2M / 261 MB** | **6.3x / 12.6x** |

---

## Three-Stage Label-Free Distillation

All training targets come from unlabeled RGB images and a frozen SAM 3 teacher (using a 2.5 MB/image cached FP16 trunk feature `xs[-1]` to avoid re-running ViT-H).

![Zero-Label Distillation Pipeline](docs/figs/fig_distillation.png)

1. **Stage 1 (Separate Encoder Compression):** We first compress the text and vision encoders independently. The 12-layer SVD text encoder is distilled image-free on open-vocabulary phrases plus `"visual"`. In parallel, `EfficientViT-L1 + FPN` is aligned to SAM 3's 256x256, 128x128, and 64x64 pyramid features using LayerNorm MSE and spatial-gradient losses so thin edges survive compression.
2. **Stage 2 (Functional Concept & Exemplar Distillation):** Feature MSE alone leaves DETR miscalibrated. We freeze both the 6E/6D DETR and the 12-layer SVD text tower, then pass unlabeled images with sampled concepts, cosine hard negatives, and 1-box exemplars through the student. Gradients flow backward through frozen DETR into `EfficientViT + FPN` and the trainable O(1) `Mask Head` to match SAM 3's presence scores, 200 O2O boxes, and instance masks.
3. **Stage 3 (Stateful Interactive Distillation):** We freeze the entire vision and concept branch so open-vocabulary and exemplar accuracy cannot drift (0.0% drift). Only `PromptEncoder` and `MaskDecoder` train on 1-to-3 corrective click rollouts and box prompts over unlabeled COCO and HQSeg images, placing each next click on the student's largest error region against SAM 3's mask, followed by exact BatchNorm recalibration.

---

## Evaluation

All models are evaluated raw (zero post-processing heuristics) on identical held-out splits using the same RNG seeds, `InteractiveClicker`, `COCOeval`, and official `CGF1Evaluator` protocols (`src/eval.py`). We cover representative benchmarks across both `EfficientViT-SAM`'s geometric suite (`COCO` 7,117 instances and `HQSeg-44K` fine boundaries) and `SAM 3`'s concept suite (official `SA-Co/Gold` 11,677 pairs, `COCO` open-vocab, `LVIS` long-tail, `RefCOCO`, 1-box exemplars, and 1-Click Find-All).

### A. Representative Multi-Modal & Interactive Benchmarks

| Held-Out Benchmark | SAM 1 (641M) | SAM 3 Teacher (860M, Native 1008²) | EfficientViT-SAM-L1 (48M) | EfficientSAM3 EV-M (97M*) | ConvNeXt-SAM3 (186M) | **Ours Turbo 104M (`896²`)** | **Ours 112M (`896²`)** | **Ours 136M (`1024²`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Supported Prompt Modes | Clicks/Box | All 5 | Clicks/Box | Concept Only (No Clicks) | All 5 | **All 5** | **All 5** | **All 5** |
| Human Training Labels | SA-1B | SA-Co+COCO | SA-1B | 5% SA-1B + SACap | 0 | **0 (Label-Free)** | **0 (Label-Free)** | **0 (Label-Free)** |
| COCO Interactive (1c / 3c / Box mIoU) | 59.1 / 78.2 / 78.3 | 67.1 / 80.8 / 79.9 | 56.8 / 74.1 / 78.9 | Unsupported | 52.6 / 71.0 / 71.5 | **57.7 / 72.9 / 73.1** | **58.2 / 73.1 / 73.0** | **60.4 / 74.7 / 73.9** |
| HQSeg-44K Fine-Boundary (1c† / 3c / Box mIoU) | 53.5 / 83.2 / 73.8 | 56.5 / 84.7 / 79.6 | 58.0 / 79.6 / 79.0 | Unsupported | 51.8 / 74.0 / — | **56.4 / 80.7 / 77.5** | **56.0 / 81.5 / 77.3** | **58.1 / 82.0 / 78.9** |
| LVIS Interactive (1c / 3c / Box mIoU) | — | 65.3 / 78.4 / 79.7 | — | Unsupported | — | **45.5 / 65.0 / 68.5** | **45.6 / 65.5 / 68.3** | **48.9 / 67.6 / 69.0** |
| COCO Open-Vocab Concept (det AP / seg AP) | — | 59.0 / 50.5 | — | 12.7 / 10.7 | 20.0 / 18.2 | **19.1 / 16.2** | **26.3 / 22.3** | **31.7 / 27.7** |
| SA-Co/Gold Open-Vocab (11,677 Pairs, Cal. cgF1) | — | 52.7 | — | 15.9 | 15.6 | **9.8** | **15.0** | **18.2** |
| LVIS Long-Tail Open-Vocab (Overall / Rare mIoU) | — | 63.2 / 53.5 | — | 22.7 / 15.1 | 32.1 / 16.5 | **28.1 / 7.2** | **31.1 / 17.6** | **36.0 / 13.8** |
| RefCOCO Referring Mask (mIoU / Pr@50) | — | 59.8 / 65.6 | — | 60.1 / 70.0 | 52.0 / 56.6 | **43.9 / 48.2** | **50.0 / 55.4** | **55.4 / 61.5** |
| 1-Box Visual Exemplar (Union / Non-Seed mIoU) | — | 74.8 / 54.0 | — | 61.1 / 12.4 | 65.2 / 32.1 | **56.7 / 29.2** | **61.3 / 30.7** | **64.0 / 41.3** |
| 1-Click Find-All (Union / Non-Seed mIoU) | — | 69.5 / 47.5 | — | Unsupported | 54.1 / 29.3 | **53.2 / 28.9** | **57.2 / 30.0** | **57.5 / 38.2** |

*\*`SAM 3 Teacher` is evaluated under its official native stretched `1008×1008` preprocessing (`results/eval_teacher_native_1008.json`, `results/eval_sam3_teacher_saco_lvis.json`, `hole_fill=0`, zero post-processing). †On ambiguous HQSeg 1-click, `SAM 3 Teacher`'s Oracle-3 (best of 3 slots) strictly leads (`76.8` vs. `74.8`), as do `2-click` (`77.2` vs. `75.8`), `3-click` (`84.7` vs. `82.0`), and `Box` (`79.6` vs. `78.9`); top-1 `1-click` reflects whole-object vs. sub-part slot ranking on `ThinObject5K`/`DIS-VD` (MIT's untouched `EfficientViT-SAM-L1` also scores `58.0` vs. `56.5`). `EfficientSAM3 (EV-M)` (`efficientsam3_efficientvit.pt`, `447 MB` FP32) has `97.44M` actual parameters, omits the interactive `sam_mask_decoder`, and uses supervised Stage-3 fine-tuning on labeled SA-1B + SACap (`results/eval_external_efficientsam3.json`).*

### B. Single-Hardware Speed & Memory Comparison (Tesla V100-PCIE-32GB, FP16, Batch=1)

Every model below is timed on the exact same `Tesla V100-PCIE-32GB` GPU (`FP16`, `B=1`, 10 warmup + 30 synchronized runs, fair `fuse_eval_conv_bn` across all applicable baselines) with isolated peak VRAM measurement (`results/bench_equal_v100_final.json`).

| Model | Params | Ckpt Size | Peak VRAM (V100) | Interactive (1-Click) | Concept (1-Prompt) | Concept (4-Prompt) | Multi-Object Mask (K=1 / 10 / 50 / 100) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SAM 1 (ViT-H, 1024x1024) | 641.1M | 2,446 MB | 5,374 MB | 189.7 ms | — | — | — |
| SAM 3 Teacher (1008x1008) | 860.1M | 3,290 MB | 5,405 MB | 289.2 ms | 348.0 ms | 448.8 ms | 11.7 / 11.7 / 11.8 / 11.8 ms (O(1)) |
| EfficientViT-SAM-L1 (1024², fused) | 47.7M | 182 MB | 472 MB | 22.5 ms | — | — | — |
| EfficientSAM3 EV-M (1008x1008) | 97.4M | 447 MB | 1,111 MB | Unsupported | 70.8 ms | 157.1 ms | 8.4 / 8.4 / 8.4 / 8.4 ms (O(1)) |
| ConvNeXt-SAM3 (896x896) | 186.0M | 356 MB | 1,797 MB | 29.3 ms | 63.9 ms | 96.9 ms | 5.1 / 5.1 / 5.1 / 5.1 ms (O(1)) |
| Single-Dec SAM3 (896x896) | 138.1M | 264 MB | 1,548 MB | 23.3 ms | 61.6 ms (123.4 @ K=100) | — | 4.2 / 8.0 / 32.7 / 65.9 ms (O(K)) |
| **EfficientViT-SAM3-Turbo (104M, 896²)** | **104.2M** | **200 MB** | **881 MB** | **22.6 ms (12.8x)** | **35.9 ms (9.7x)** | **50.9 ms (3.09x vs EV-M)** | **1.7 / 1.7 / 1.7 / 1.7 ms (O(1))** |
| **EfficientViT-SAM3-112M (Ours, 896²)** | **112.0M** | **215 MB** | **954 MB** | **22.5 ms (12.9x)** | **47.7 ms (7.3x)** | **79.6 ms (1.98x vs EV-M)** | **5.1 / 5.1 / 5.1 / 5.3 ms (O(1))** |
| **EfficientViT-SAM3-136M (Ours, 896²)** | **136.2M** | **261 MB** | **1,043 MB** | **23.1 ms (12.5x)** | **57.5 ms (6.1x)** | **92.3 ms (1.70x vs EV-M)** | **5.3 / 5.3 / 5.4 / 5.5 ms (O(1))** |
| **EfficientViT-SAM3-136M (Ours, 1024²)** | **136.2M** | **261 MB** | **1,129 MB** | **27.7 ms (10.5x)** | **73.2 ms (4.8x)** | **119.8 ms (1.31x vs EV-M)** | **6.4 / 6.4 / 6.5 / 6.6 ms (O(1))** |

---

## Error Analysis: Where Our Student Still Trails SAM 3

To understand where the remaining accuracy gap to the 860M SAM 3 teacher comes from, we ran oracle query-selection and per-scale diagnostics. Four clear bottlenecks stand out:

![Error and Failure-Mode Analysis](docs/figs/fig_error_analysis.png)

1. **Long-tail recognition rather than spatial localization:** When we take the best-matching box among the student's 200 DETR queries (oracle box selection), mIoU reaches 85.8% on COCO and 80.6% (92.6% R@50) on LVIS Rare. Replacing only the student's image-level presence score with the teacher's lifts LVIS Rare mIoU from 20.5% to 41.1%. In other words, the student usually locates rare objects cleanly, but its classification and presence confidence drop on long-tail nouns that rarely appear in unlabeled COCO images.
2. **Small-object resolution on a stride-16 grid:** On large objects, `EfficientViT-SAM3` reaches 43.0 det AP and 41.2 seg AP, but accuracy falls to 19.8 det AP and 14.3 seg AP on small (<32x32) objects. Because DETR operates on a single 64x64 map, tiny objects span only 1 to 4 tokens, where `EfficientViT`'s linear ReLU attention smooths localized spikes more than ViT-H's quadratic softmax attention.
3. **Interactive refinement and fine boundaries:** Under matched stateful 3-click evaluation, `EfficientViT-SAM3` retains 95.9% of SAM 3's `HQSeg-44K` accuracy (81.2% vs. 84.7% mIoU; 71.4 vs. 77.2 BIoU) and outperforms SAM-1 `EfficientViT-SAM-L1` (79.5% mIoU, 70.8 BIoU). Remaining interactive errors concentrate on tiny crowded instances (below 32x32 pixels) where coarse stride-16 features lose fine separation.
4. **Fine attribute contrasts and occluded secondary instances:** On positive `SA-Co` phrases, mask quality when triggered is reasonably strong (57% to 69% `pos_macro_F1`), but subtle state or attribute contrasts (such as distinguishing open vs. closed objects) reduce image-level `IL_MCC` (40 to 53). Similarly, on 1-box exemplars, seed-inclusive union mIoU is 61.8%, while non-seed discovery is 41.2% (vs. 54.0% for SAM 3), mostly due to missed heavily occluded secondary instances.

![Part-vs.-whole single-click resolution](docs/figs/fig_s_mot_partwhole.png)
*Single-click ambiguity: SAM-1 `EfficientViT-SAM` segments a local patch, while `EfficientViT-SAM3` resolves the whole object.*

![1-Box Exemplar and 1-Click Find-All](docs/figs/fig_s_exemplar_find_all.png)
*Multi-instance 1-Box Exemplar and 1-Click Find-All decoded in parallel from a single vision pass.*

---

## Quickstart

The codebase is self-contained in three files with no legacy imports: [`src/model.py`](src/model.py), [`src/train.py`](src/train.py), and [`src/eval.py`](src/eval.py).

```python
import sys
sys.path.insert(0, "src")
from model import SAM3StudentPredictor

pred = SAM3StudentPredictor.from_pretrained("checkpoints/efficientvit_sam3_136m.pt")
pred.set_image(rgb_image)

mask_pt, iou, low_res = pred.predict_points(pts, lbls)                   # 1/2/3-Click
mask_bx, iou = pred.predict_box(box_xyxy)                                # Box
text_out = pred.predict_text(["brown leather handbag"], threshold=0.35)  # Open-Vocab Text
ex_out = pred.predict_exemplar(seed_box_xyxy, threshold=0.35)            # 1-Box Exemplar
all_out = pred.predict_click_find_all(single_click_xy, threshold=0.35)   # 1-Click Find-All
```

```bash
# Push-the-button reproduction script (self-test, live demo, full eval, or full 3-stage training)
./reproduce.sh --self-test     # Verify all 5 prompt modes + latency on CUDA / MPS / CPU (~30s)
./reproduce.sh --demo          # Launch live single-model 5-mode studio on http://127.0.0.1:7860
./reproduce.sh --eval          # Run full protocol-matched raw evaluation (zero post-processing)
./reproduce.sh --train         # Run full 3-stage zero-label distillation pipeline
```

Or invoke individual scripts directly:

```bash
# Cache SAM 3 FP16 trunk features once (2.5 MB/img, zero human labels)
python src/train.py --build_teacher_cache --teacher_cache_dir data/sam3_tcache

# Stage 1 -> Stage 2 -> Stage 3 zero-label distillation
python src/train.py --phase pyramid     --img_size 1024 --teacher_cache_dir data/sam3_tcache --out_ckpt checkpoints/p1.pt
python src/train.py --phase grounding   --warmstart_student_ckpt checkpoints/p1.pt --neck_variant dual_global --vocab_file data/zero_label_vocab_broad.txt --teacher_cache_dir data/sam3_tcache --out_ckpt checkpoints/p2.pt
python src/train.py --phase interactive --init_ckpt checkpoints/p2.pt --num_rollout_clicks 4 --teacher_cache_dir data/sam3_tcache --out_ckpt checkpoints/final.pt

# Launch live interactive 5-mode demo (CUDA / Apple Silicon MPS / CPU)
python demo.py                 # Launch 136.2M EfficientViT-SAM3 interactive studio (1024^2)

# Protocol-matched raw evaluation (zero post-processing heuristics)
python src/eval.py --mode full --ckpt checkpoints/final.pt --out_json results/eval_full_final.json
```
