# Distilling SAM 3 into EfficientViT-SAM

**Authors:** Nicole Lipschitz, Arjun Melwani, Harshil Avlani (MIT)

Two-step feature and confidence-filtered mask distillation from **SAM 3** (`860M` params) into **EfficientViT-SAM** (`L0`, `L1`, and ultra-compact `B0`), followed by 4-minute feature-guided quantization-aware training (`INT8` & `4-bit` STE QAT).

---

## Headline Results

| Model | Params | Size (MB) | H100 Img/s | COCO AP | COCO 1-Click | COCO Large | HQSeg Box | HQSeg 1-Click | HQSeg BIoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| SAM 3 (Teacher) | 860.1M | 3,450.0 | 47.9 | 46.9 | 67.1 | 67.6 | 79.5 | 56.4 | 49.6 |
| EfficientViT-SAM-L0 (SAM 1) | 34.8M | 133.0 | 761.6 | **45.7** | 55.6 | 62.3 | 78.2 | 57.4 | 48.7 |
| **Ours (L0, FP16)** | 34.8M | 133.0 | **761.6** | 38.4 | **58.1** | **74.2** | **79.6** | **70.1** | **59.0** |
| **Ours (L1, FP16)** | 47.7M | 182.1 | 626.6 | 38.7 | **59.0** | **75.1** | **79.5** | **70.0** | **59.0** |
| **Ours (L0, INT8 QAT)** | 34.8M | **33.6** | 747.3 | 38.3 | **58.1** | **74.2** | **79.6** | **69.9** | **58.8** |
| **Ours (L0, 4-bit QAT)** | 34.8M | **20.9** | 747.3 | 37.8 | **57.5** | **73.6** | **79.3** | **69.6** | **58.3** |
| **Ours-Tiny (B0, 4-bit QAT)** | **5.1M** | **4.7** | **2,114.3** | 27.5 | 43.3 | 59.6 | 64.6 | 54.1 | 39.5 |

---

## Repository Structure

```text
.
├── report.tex / report.pdf             # Final research report (NeurIPS 2025 format)
├── poster.tex / poster.pdf             # 36×24 in landscape academic research poster
├── main.tex / main.pdf                 # Original project proposal (NeurIPS 2025 format)
├── pitch_deck.tex / pitch_deck.pdf     # 16-slide academic presentation
├── references.bib / neurips_2025.sty   # LaTeX bibliography & style
├── src/
│   ├── models_wrapper.py               # Unified SAM 3 & EfficientViT-SAM wrappers
│   ├── tinyml_models.py                # EfficientViT-SAM-B0, Conv+BN folding, quantization
│   ├── datasets_zip.py                 # Zero-extraction COCO & HQSeg-44K zip loaders
│   ├── metrics.py                      # IoU, Boundary IoU (BIoU), interactive clicker
│   ├── cache_sam3_features.py          # Offline FP16 SAM 3 feature caching (50K images)
│   ├── train_feature_kd.py             # Step 1: LayerNormed MSE feature alignment (L0/L1)
│   ├── train_tiny_feat_kd.py           # Step 1: Feature alignment for EfficientViT-SAM-B0
│   ├── train_mask_kd.py                # Step 2: Prompted hard/soft mask distillation
│   ├── train_stage3_dereg.py           # Step 2: Confidence-filtered mask KD + 128^2 crop loss
│   ├── train_qat_tinyml.py             # 1,000-step STE feature-guided QAT (INT8 / 4-bit)
│   ├── compress_and_eval_tinyml.py     # PTQ / QAT packing & evaluation
│   ├── eval_suite.py                   # Zero-shot COCO (ViTDet AP, 1/3-click) & HQSeg-44K eval
│   ├── bench_h100_speed.py             # H100 latency & throughput benchmarking
│   ├── bench_h100_tinyml.py            # H100 benchmarking for BN-fused L0/L1/B0/B1
│   ├── generate_single_purpose_plots_cpu.py      # Academic STIX-serif quantitative plots
│   ├── generate_single_purpose_visuals_gpu.py    # Single-purpose qualitative & PCA visuals
│   ├── generate_sam1_teacher_motivation_gpu.py   # SAM 1 (ViT-H) vs. SAM 3 motivation panels
│   └── plot_and_export_results.py                # LaTeX/CSV results table exporters
├── cluster_scripts/                    # MIT ORCD Slurm (.sbatch) & launcher scripts
└── results/
    ├── EXPERIMENT_NOTES.md             # Full experiment log & checkpoint mapping
    ├── eval_*.json                     # Complete zero-shot benchmark JSONs
    ├── h100_*_benchmark.json           # H100 latency & throughput JSONs
    ├── histories/                      # Training loss & validation trajectories
    ├── academic_figs/                  # Publication-grade vector PDF figures
    ├── main_results_table.tex          # Auto-generated LaTeX main results table
    └── ablation_table.tex              # Auto-generated LaTeX ablation table
```

---

## Reproducing Plots & Slides

```bash
# Regenerate all quantitative STIX-serif plots locally from results/eval_*.json
python3 src/generate_single_purpose_plots_cpu.py

# Compile the 19-slide Beamer presentation
pdflatex pitch_deck.tex && pdflatex pitch_deck.tex
```

> **Note:** Model checkpoints (`.pt` / `.pth`) and dataset archives are excluded via `.gitignore` due to size. See [results/EXPERIMENT_NOTES.md](results/EXPERIMENT_NOTES.md) for the exact checkpoint-to-metric mapping and `cluster_scripts/` for full Slurm training/evaluation commands.
