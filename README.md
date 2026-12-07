# EfficientViT-SAM3

**Label-Free Distillation of SAM 3 into a Portable Multi-Prompt Segmentation Model**

*Nicole Lipschitz, Arjun Melwani, Harshil Avlani — Massachusetts Institute of Technology*

[![Weights on Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-havlani%2Fefficientvit--sam3-yellow)](https://huggingface.co/havlani/efficientvit-sam3) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

EfficientViT-SAM3 distills [SAM 3](https://arxiv.org/abs/2511.16719) (860M parameters, 3.29 GB) into a single **136.2M-parameter (261 MB)** model trained strictly from unlabeled images and frozen SAM 3 predictions, without human masks, boxes, or captions. It supports all five SAM 3 prompt modes—clicks, bounding boxes, open-vocabulary text, 1-box visual exemplars, and 1-Click Find-All—while running interactive clicks **10.5× faster** (27.7 ms vs. 289.2 ms) and open-vocabulary text **4.8× faster** (73.2 ms vs. 348.0 ms) on a Tesla V100.

![Qualitative Comparisons](docs/figs/fig_qualitative_clean.jpg)
*Qualitative comparisons (1024×1024): 1-Click Ambiguity (SAM-1 vs. Ours), 1-Click Find-All (ConvNeXt-SAM3 vs. Ours), and 1-Box Visual Exemplar (SAM-1 vs. Ours). See [`docs/demo_video.mp4`](docs/demo_video.mp4) for a live 5-mode walkthrough.*

---

## Architecture

SAM 3 encodes an image once into a multi-scale feature pyramid and feeds two downstream branches: an **interactive branch** (clicks/box → single target mask) and a **concept branch** (text or visual exemplar → 6E/6D DETR + parallel mask head → all matching instances). Because 95% of SAM 3's 860M parameters sit in its ViT-H vision encoder (461.8M) and 24-layer text encoder (354.0M), EfficientViT-SAM3 replaces only those two encoders while keeping SAM 3's downstream heads intact:

```text
Image (1024×1024) ──▶ EfficientViT-L1 + Global-Context FPN (51.3M, 9.0× smaller)
                          ├──▶ [Interactive] Clicks/Box ──▶ PromptEnc ──▶ MaskDecoder (4.2M) ──▶ Mask
                          └──▶ [Concept]     12L SVD-192 Text (48.0M, 7.4× smaller) / GeometryEnc
                                             ──▶ Frozen SAM 3 DETR (23.0M) ──▶ O(1) SegHead (2.3M) ──▶ Boxes & Masks
```

- **Vision Encoder (`51.3M`, `9.0×` smaller):** Linear-attention EfficientViT-L1 + multi-scale ($256^2, 128^2, 64^2$) feature pyramid + lightweight $16\times 16$ spatial-reduction global attention block (`+0.20M`).
- **Text Encoder (`48.0M`, `7.4×` smaller):** 12-layer rank-192 SVD compression of SAM 3's 49K BPE encoder with a frozen orthogonal vocabulary basis (`9.5M`) and native `"visual"` exemplar token.
- **Three-Stage Label-Free Distillation:** (1) vision pyramid and text alignment; (2) functional grounding through the frozen DETR with intermediate supervision and WiSE-FT; (3) decoupled 4-click and jittered-box interactive rollout distillation.

---

## Results

All latencies are measured on a single Tesla V100-PCIE-32GB (FP16, batch size 1). SAM 3 Teacher is evaluated with its native stretched $1008\times 1008$ input; EfficientViT-SAM3 is evaluated at $1024\times 1024$.

![Accuracy Retention and End-to-End Latency](docs/figs/fig_retention_and_speed.png)

| Benchmark / Metric | SAM 1 (641M) | SAM 3 Teacher (860M) | EViT-SAM (48M) | EfficientSAM3 EV-M (97M) | ConvNeXt-SAM3 (186M, CNN) | **EfficientViT-SAM3 (136M, Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Prompt Modes | Click / Box | All 5 | Click / Box | Concept Only | All 5 | **All 5** |
| Human Labels | SA-1B | SA-Co+ | SA-1B | SA-1B + Cap | None | **None** |
| Checkpoint / Peak VRAM | 2,446 / 5,374 MB | 3,290 / 5,405 MB | 182 / 472 MB | 447 / 1,111 MB | 356 / 1,797 MB | **261 / 1,129 MB** |
| 1-Click / 1-Prompt Text | 189.7 ms / — | 289.2 / 348.0 ms | 22.5 ms / — | — / 70.8 ms | 29.3 / 63.9 ms | **27.7 / 73.2 ms** |
| COCO Interactive (1c / 3c / Box) | 59.1 / 78.2 / 78.3 | 67.1 / 80.8 / 79.9 | 56.8 / 74.1 / 78.9 | — | 52.6 / 71.0 / 71.5 | **60.4 / 74.7 / 73.9** |
| HQSeg-44K (1c / 3c / Box) | 53.5 / 83.2 / 73.8 | 56.5 / 84.7 / 79.6 | 58.0 / 79.6 / 79.0 | — | 51.8 / 74.0 / — | **58.1 / 82.0 / 78.9** |
| LVIS Interactive (1c / 3c / Box) | — | 65.3 / 78.4 / 79.7 | — | — | — | **48.9 / 67.6 / 69.0** |
| COCO Concept (det / seg AP) | — | 59.0 / 50.5 | — | 12.7 / 10.7 | 20.0 / 18.2 | **31.7 / 27.7** |
| SA-Co/Gold (Calibrated cgF1) | — | 52.7 | — | 15.9 | 15.6 | **18.2** |
| LVIS-300 (All / Rare mIoU) | — | 63.2 / 53.5 | — | 22.7 / 15.1 | 32.1 / 16.5 | **36.0 / 13.8** |
| RefCOCO (mIoU / Pr@50) | — | 59.8 / 65.6 | — | 60.1 / 70.0 | 52.0 / 56.6 | **55.4 / 61.5** |
| 1-Box Exemplar (All / Non-Seed) | — | 74.8 / 54.0 | — | 61.1 / 12.4 | 65.2 / 32.1 | **64.0 / 41.3** |
| 1-Click Find-All (All / Non-Seed) | — | 69.5 / 47.5 | — | — | 54.1 / 29.3 | **57.5 / 38.2** |

---

## Installation & Quickstart

```bash
git clone https://github.com/HAvlani/sam3-efficientvit-distillation.git
cd sam3-efficientvit-distillation
pip install -r requirements.txt
```

The released checkpoint ([`havlani/efficientvit-sam3`](https://huggingface.co/havlani/efficientvit-sam3), `261 MB` BF16) is **automatically downloaded** from Hugging Face on first run (or placed manually at `checkpoints/efficientvit_sam3_136m.pt`). Use `reproduce.sh` to run any workflow:

```bash
./reproduce.sh --self-test    # Verify all 5 prompt modes on CUDA / MPS / CPU
./reproduce.sh --demo         # Launch interactive Gradio demo on http://127.0.0.1:7860
./reproduce.sh --eval         # Run full evaluation suite (src/eval.py)
./reproduce.sh --train        # Run 3-stage label-free distillation (src/train.py)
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
│   └── demo_helpers.py   # Rendering overlays, SAM-1 baseline wrapper, and self-test
├── demo.py               # Interactive 5-mode Gradio demo
├── reproduce.sh          # One-command reproduction script
├── data/                 # Standalone open-vocabulary phrase list
├── examples/             # Sample images for the interactive demo
├── docs/                 # Demo video and paper figures
└── results/              # Audited benchmark and latency JSON logs
```

---

## License

Research release under the [MIT License](LICENSE).
