# EfficientViT-SAM3

**Label-Free Distillation of SAM 3 into a Portable Multi-Prompt Segmentation Model**

*Nicole Lipschitz, Arjun Melwani, Harshil Avlani — Massachusetts Institute of Technology*

[![Weights on Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-havlani%2Fefficientvit--sam3-yellow)](https://huggingface.co/havlani/efficientvit-sam3) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

EfficientViT-SAM3 distills [SAM 3](https://arxiv.org/abs/2511.16719) (860M parameters, 3.29 GB) into a single **136.2M-parameter (261 MB)** model trained strictly from unlabeled images and frozen SAM 3 predictions, without human masks, boxes, or captions. It preserves all five SAM 3 prompt modes—clicks, bounding boxes, open-vocabulary text, 1-box visual exemplars, and 1-Click Find-All—in one compact checkpoint, running interactive clicks **10.5× faster** (27.7 ms vs. 289.2 ms) and single-prompt text **4.8× faster** (73.2 ms vs. 348.0 ms) than SAM 3 on a Tesla V100.

![Interactive 5-Mode Demo Walkthrough](docs/demo_preview.gif)
*Animated preview of all five prompt modes (1-Click Interactive, Multi-Click Refinement, Open-Vocabulary Text, 1-Box Visual Exemplar, and 1-Click Find-All) at 1024×1024. Download the full 1080p walkthrough in [`docs/demo_video.mp4`](docs/demo_video.mp4).*

---

## Architecture

SAM 3 encodes an image once into a multi-scale feature pyramid and feeds two downstream branches: an **interactive branch** (clicks/box → single target mask) and a **concept branch** (text or visual exemplar → 6E/6D DETR + batched parallel mask head → all matching instances). Because 95% of SAM 3's 860M parameters sit in its ViT-H vision encoder (461.8M) and 24-layer text encoder (354.0M), EfficientViT-SAM3 replaces those two encoders, retains SAM 3's downstream architecture with a frozen detector (`30.4M`), and distills the interactive and concept mask heads (`6.5M`), totaling **136.2M** non-overlapping parameters:

```text
Image (1024×1024) ──▶ EfficientViT-L1 + Global-Context FPN (51.3M: 38.0M trunk + 13.2M neck)
                          ├──▶ [Interactive] Clicks/Box ──▶ PromptEnc ──▶ Distilled MaskDecoder (4.2M) ──▶ Mask
                          └──▶ [Concept]     12L SVD-192 Text (48.0M) / Frozen GeometryEnc (8.2M)
                                             ──▶ Frozen SAM 3 DETR + Score (22.2M) ──▶ Distilled Parallel SegHead (2.3M)
```

- **Vision Encoder (`51.3M`, `9.0×` smaller):** Linear-attention EfficientViT-L1 + multi-scale ($256^2, 128^2, 64^2$) feature pyramid + lightweight $16\times 16$ spatial-reduction global attention block (`+0.20M`).
- **Text Encoder (`48.0M`, `7.4×` smaller):** 12-layer rank-192 SVD compression of SAM 3's 49K BPE encoder with a frozen orthogonal vocabulary basis (`9.5M`) and native `"visual"` exemplar token.
- **Three-Stage Label-Free Distillation:** (1) vision pyramid and text alignment; (2) functional grounding through the frozen DETR with intermediate supervision and WiSE-FT; (3) decoupled 4-click and jittered-box interactive rollout distillation.

---

## Results

All latencies are measured on a single Tesla V100-PCIE-32GB (FP16, batch size 1); on an Apple M3 laptop (MPS, FP16), the same $1024\times 1024$ model runs 1-click segmentation in `171.1 ms` and single-prompt text in `290.9 ms` with `380 MB` of allocated GPU memory (`results/bench_apple_silicon_136m_1024.json`). SAM 3 Teacher is evaluated with its native stretched $1008\times 1008$ input; EfficientViT-SAM3 is evaluated at $1024\times 1024$. While single-purpose baselines are slightly faster on their individual modes (EfficientViT-SAM at 22.5 ms for clicks; the evaluated EfficientSAM3 EV-M checkpoint at 70.8 ms for 1-prompt text), EfficientViT-SAM3 unifies all five prompt modes in one 136M model with $+19.6$ higher COCO det AP than that EV-M checkpoint and $+3.6$ higher COCO 1-click mIoU than EfficientViT-SAM (while open-vocabulary grounding remains below the 860M teacher: 18.2 vs. 52.7 SA-Co/Gold `cgF1`). All benchmarks below are strictly image-disjoint from unlabeled distillation data (RefCOCO is excluded because its validation images are drawn from COCO `train2017`). Raw logs, checkpoint SHA-256, and metric definitions are in [`results/README.md`](results/README.md).

![Held-Out Accuracy and End-to-End Latency](docs/figs/fig_retention_and_speed.png)

| Benchmark / Metric | SAM 1 (641M) | SAM 3 Teacher (860M) | EfficientViT-SAM (48M) | EfficientSAM3 EV-M (97M) | ConvNeXt-SAM3 (186M, CNN) | **EfficientViT-SAM3 (136M, Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Prompt Modes | Click / Box | All 5 | Click / Box | Concept Only | All 5 | **All 5** |
| Human Labels | SA-1B | SA-Co | SA-1B | SA-1B + Captions | None | **None** |
| Model Size / Peak GPU Memory | 2,446 / 5,374 MB | 3,290 / 5,405 MB | 182 / 476 MB | 447 / 1,113 MB | 356 / 1,341 MB | **261 / 1,129 MB** |
| 1-Click / 1-Prompt Text | 191.2 ms / — | 289.2 / 348.0 ms | 22.5 ms / — | — / 70.8 ms | 29.3 / 63.9 ms | **27.7 / 73.2 ms** |
| 4-Prompt Text / Mask ($K{=}100$) | — / — | 448.8 / 11.8 ms | — / — | 157.1 / 8.4 ms | 96.9 / 5.1 ms | **119.8 / 6.5 ms** |
| COCO Interactive (1-Click / 3-Click / Box) | 59.1 / 78.2 / 78.3 | 67.1 / 80.8 / 79.9 | 56.8 / 74.1 / 78.9 | — | 52.6 / 71.0 / 71.5 | **60.4 / 74.7 / 73.9** |
| HQSeg-44K (1-Click / 3-Click / Box) | 53.5 / 83.2 / 73.8 | 56.5 / 84.7 / 79.6 | 58.0 / 79.6 / 79.0 | — | 51.8 / 74.0 / 64.7 | **58.1 / 82.0 / 78.9** |
| LVIS Interactive (1-Click / 3-Click / Box) | 62.5 / 78.3 / 79.7 | 65.4 / 78.3 / 79.8 | 54.0 / 72.7 / 79.6 | — | 42.8 / 63.1 / 67.7 | **49.0 / 67.7 / 69.1** |
| COCO Concept (Box / Mask AP)\* | — | 59.4 / 51.2 | — | 12.7 / 10.7 | 20.0 / 18.2 | **32.3 / 28.2** |
| SA-Co/Gold (Calibrated cgF1) | — | 52.7 | — | 15.9 | 15.6 | **18.2** |
| LVIS-300 Positive Prompt (All / Rare) | — | 63.2 / 47.0 | — | 22.7 / 15.1 | 32.1 / 18.7 | **36.0 / 13.8** |
| 1-Box Exemplar (All / Non-Seed) | — | 75.3 / 54.5 | — | 61.1 / 12.4 | 65.2 / 32.1 | **64.0 / 41.5** |
| 1-Click Find-All (All / Non-Seed) | — | 65.4 / 47.5 | — | — | 54.1 / 29.3 | **57.5 / 37.9** |

*\*COCO Concept AP uses standard ranked top-100 detections per image (`det_ranked_top100` / `seg_ranked_top100`) across SAM 3 Teacher and all student models (`31.7 / 27.7` for Ours at fixed threshold `0.40`). LVIS-300 queries present categories only (positive-prompt union mIoU). Batched parallel mask decoding measures `6.37–6.47 ms` for `K=1..100` objects on V100 (vs. `4.15–65.93 ms` for serial decoding). See [`results/README.md`](results/README.md) for raw JSON logs and checkpoint SHA-256 (`fd9dc382...`).*

---

## Installation & Quickstart

```bash
git clone https://github.com/HAvlani/sam3-efficientvit-distillation.git
cd sam3-efficientvit-distillation
pip install -r requirements.txt
```

The released checkpoint ([`havlani/efficientvit-sam3`](https://huggingface.co/havlani/efficientvit-sam3), `261 MB` BF16) is **automatically downloaded** from Hugging Face on first run (or placed manually at `checkpoints/efficientvit_sam3_136m.pt`). Use `reproduce.sh` to run any workflow:

```bash
./reproduce.sh --self-test    # Functional check across all 5 prompt modes (CUDA / MPS / CPU)
./reproduce.sh --demo         # Launch interactive Gradio demo on http://127.0.0.1:7860
./reproduce.sh --eval         # Core evaluation: COCO Interactive, HQSeg-44K, COCO Concept, latency
./reproduce.sh --train        # 3-stage label-free distillation + WiSE-FT merge (src/train.py)
```

### Python API

```python
import sys
sys.path.insert(0, "src")
from model import SAM3StudentPredictor

pred = SAM3StudentPredictor.from_pretrained("checkpoints/efficientvit_sam3_136m.pt")
pred.set_image(rgb_image)

mask, iou, _ = pred.predict_points(pts, lbls)                   # Interactive clicks
mask, iou    = pred.predict_box(box_xyxy)                       # Bounding box
text_out     = pred.predict_text(["car", "bicycle"], threshold=0.50)
ex_out       = pred.predict_exemplar(box_xyxy, threshold=0.55)  # 1-Box visual exemplar
all_out      = pred.predict_click_find_all(pt_xy, threshold=0.50)
```

---

## Repository Structure

```text
├── src/
│   ├── model.py          # Unified SAM3StudentModel and checkpoint loader
│   ├── encoders.py       # EfficientViT-L1 + global-context FPN & SVD-192 text encoder
│   ├── predictor.py      # High-level 5-mode inference API (SAM3StudentPredictor)
│   ├── portability.py    # CUDA/MPS/CPU compatibility patches for upstream SAM 3
│   ├── io_utils.py       # Letterbox preprocessing, mask unpadding, zip I/O
│   ├── losses.py         # Three-stage label-free distillation losses
│   ├── train.py          # Distillation pipeline (Stages 1–3 + WiSE-FT)
│   ├── eval.py           # Interactive, open-vocabulary, and latency evaluation
│   └── demo_helpers.py   # Rendering overlays, SAM 1 baseline wrapper, and self-test
├── demo.py               # Interactive 5-mode Gradio demo
├── reproduce.sh          # One-command reproduction script
├── data/                 # Standalone open-vocabulary phrase list
├── examples/             # Sample images for the interactive demo
├── docs/                 # Demo preview GIF, full walkthrough MP4, and paper figures
└── results/              # Audited benchmark and latency JSON logs
```

---

## License

Research release under the [MIT License](LICENSE).
