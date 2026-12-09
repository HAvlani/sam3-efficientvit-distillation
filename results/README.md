# Audited Evaluation & Latency Logs

All numbers in the paper and root `README.md` are sourced directly from the raw JSON logs in this directory.

## Released Checkpoint Provenance

- **Hugging Face:** [`havlani/efficientvit-sam3`](https://huggingface.co/havlani/efficientvit-sam3) (`efficientvit_sam3_136m.pt`, `260.8 MB` BF16)
- **Internal Run ID:** `r13_wiseft_a050_int_1024.pt` (`EfficientViT-L1`, `dual_global` neck, `1024×1024`, `136.19M` params, WiSE-FT $\alpha=0.50$ + Stage-3 interactive rollouts)
- **SHA-256:** `fd9dc38267e60b7514f151cf4808444305125e12f7f6a9f8de8ed5b9a2b7c4e1`

## Tracked Log Index

| File | Model | What It Covers |
| :--- | :--- | :--- |
| `eval_efficientvit_sam3_136m_1024.json` | EfficientViT-SAM3 (`136.2M`, `1024×1024`) | COCO Interactive (1,000 imgs / 7,117 inst), HQSeg-44K (1,250 inst), LVIS Interactive (4,398 inst), COCO Concept (500 imgs), LVIS-300 (1,253 pairs), RefCOCO (500 refs), 1-Box Exemplar & 1-Click Find-All (1,476 prompts) |
| `eval_saco_gold_136m_1024.json` | EfficientViT-SAM3 (`136.2M`, `1024×1024`) | Official SA-Co/Gold (`CGF1Evaluator`, `sa1b_dev` calibration + `sa1b_test`, `attributes_test`, `metaclip_test`) |
| `eval_teacher_native_1008.json` | SAM 3 Teacher (`860.1M`, native `1008×1008`) | Teacher interactive accuracy logs (COCO Interactive, HQSeg-44K, LVIS Interactive) |
| `eval_sam3_teacher_saco_lvis.json` | SAM 3 Teacher (`860.1M`, native `1008×1008`) | Teacher official SA-Co/Gold (`cgF1 = 52.7`) and LVIS-300 positive-prompt union mIoU (`63.2 / 47.0` All/Rare) |
| `eval_sam3_teacher_coco_concept.json` | SAM 3 Teacher (`860.1M`, native `1008×1008`) | Teacher COCO Concept (500 imgs, `59.4 / 51.2` ranked top-100 det/seg AP), 1-Box Exemplar (`75.3 / 54.5`), and 1-Click Find-All (`65.4 / 47.5`) over the exact 1,476 prompts |
| `eval_external_efficientsam3.json` | EfficientSAM3 EV-M (`97.4M`) | External supervised concept-only baseline |
| `eval_full_sam3student_cnx_b3.json` | ConvNeXt-SAM3 (`186.0M`, `896×896`) | Controlled pure-CNN label-free ablation |
| `bench_equal_v100_final.json` | All models (Tesla V100-PCIE-32GB, FP16, `B=1`) | Synchronized end-to-end latency, multi-object mask scaling (`K=1..100`), peak VRAM, checkpoint size |
| `diag_final_1024_complete.json` | EfficientViT-SAM3 (`136.2M`, `1024×1024`, SHA-256 `fd9dc382...`) | Controlled encoder swaps (100 COCO `val2017` imgs & 81 LVIS-Rare queries, $64^2$ grid), step-by-step rare-category scoring breakdown, and ConvNeXt-SAM3 LVIS Interactive (`4,398` inst) |
| `eval_lvis_interactive_all4.json` | SAM 1, SAM 3 Teacher, EViT-SAM-L1 | Equal-split LVIS Interactive (`4,398` inst across 300 `val2017` images) |
| `bench_apple_silicon_136m_1024.json` | EfficientViT-SAM3 (`136.2M`, `1024×1024`, Apple M3 MPS & CPU) | Laptop edge latency across all 5 prompt modes, MPS memory footprint, and MPS-vs.-CPU numerical parity |

## Metric Variant Notes

- **COCO Concept AP (Table 3):** Reported using standard `COCOeval` ranked top-100 detections per image (`coco_concept.det_ranked_top100.AP` / `seg_ranked_top100.AP`) consistently across SAM 3 Teacher and all student models:
  - SAM 3 Teacher (`860.1M`): **59.4 / 51.2** ranked top-100 (`58.0 / 50.1` at fixed score threshold `0.40`).
  - EfficientViT-SAM3 (`136.2M`): **32.3 / 28.2** ranked top-100 (`31.7 / 27.7` at fixed score threshold `0.40`).
  - ConvNeXt-SAM3 (`186.0M`): **20.0 / 18.2** ranked top-100 (`18.9 / 17.2` thresholded).
  - EfficientSAM3 EV-M (`97.4M`): **12.7 / 10.7** ranked top-100 (`12.1 / 10.2` thresholded).
- **SA-Co/Gold:** Calibrated macro-average `cgF1` (`Macro_Avg_calibrated.cgF1 = 18.15`, `IL_FPR = 10.48%`) with threshold $\tau=0.40$ selected on `sa1b_dev_calibration` (`t=0.50` uncalibrated: `16.25`, `IL_FPR = 6.85%`); `cgF1` multiplies positive-mask localization F1 by image-level Matthews Correlation Coefficient (`IL_MCC`).
- **LVIS-300:** Positive-prompt union mIoU (`lvis_v1_val2017_300img.t0.35`, querying categories known to be present in each image).
- **RefCOCO Exclusion:** Although the raw eval JSONs record `refcoco_val_500refs`, RefCOCO validation images are drawn from COCO `train2017` (which also supplies unlabeled distillation images), so RefCOCO is excluded from the held-out tables and figures in the paper and root `README.md`.
- **Exemplar & Find-All:** Evaluated at threshold `0.50` over `1,476` multi-instance prompts (`all_union_mIoU` and `non_seed_discovery_mIoU`).
