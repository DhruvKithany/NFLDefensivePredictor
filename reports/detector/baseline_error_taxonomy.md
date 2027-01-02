# Set B Baseline Error Taxonomy and Fine-Tune Go/No-Go (Part 17)

Date: 2027-01-02
Split evaluated: **`val` only** (`73` images, `1,444` kept on-field helmet boxes, `60` disjoint play groups; `test_gold` untouched)
Track: **Track H (geometry-mismatched diagnostic for body detectors vs helmet GT boxes)**

## 1. Frozen Baseline Validation Table (`val`, n=73 frames, 1,444 helmet boxes)

| Arm | Model / Path | `imgsz` / `conf` / `iou` | Total Preds | `ref` Excl. | Center-Inside Rate | 1-to-1 Center-Inside | Recall @ IoU 0.10 / 0.25 / 0.50 | Count MAE / Bias | Mean Latency (CPU) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| **B0** | `gridiron_b0` (`gridiron_yolov8.pt`) | `1280` / `0.16` / `0.62` | 1,794 | 147 | **85.46%** | **78.39%** | 0.1434 / 0.0111 / 0.0007 | **6.49** / +4.79 | 1,051.1 ms |
| **B4** | `coco_b4` (`yolov8n.pt`, person) | `640` / `0.25` / default | 1,817 | 0 | 70.01% | 59.14% | 0.1053 / 0.0021 / 0.0007 | 11.99 / +5.11 | 236.5 ms |
| **B3** | `setA_b3` (`setA_detector.pt`, control) | `480` / `0.25` / default | **6,433** | 0 | 58.93% | 55.12% | 0.5450 / 0.2812 / 0.0346 | **68.34** / +68.34 | 64.5 ms |

Notes:
- **Zero em dashes**; plain hyphens only.
- `exact22_helmets_rate` is `0.00%` (0/30 eligible frames) for B0 and B3, and `3.33%` (1/30, `exact22_helmets_matched_rate = 0.00%`) for B4.
- All 3 baselines achieve near-zero mAP@0.50 (`0.0000` B0, `0.0000` B4, `0.0007` B3) strictly because body bounding boxes are ~4x to 8x taller than helmet bounding boxes. **Do not interpret those IoU@0.50 values as player-detection recall.**

## 2. Error Taxonomy Findings

1. **Synthetic domain collapse (B3 `setA_b3`):** Despite `0.9624` mAP@0.5 on rendered synthetic Set A, `setA_b3` emits `6,433` detections across `73` real frames (`88.1` predictions/frame, count bias **`+68.34`**, MAE **`68.34`**). This empirically confirms that Set A synthetic mAP is not broadcast evidence.
2. **Gridiron beats COCO person meaningfully (B0 vs B4):** `gridiron_b0` improves center-inside-body-box coverage by **+15.44 pp** (`85.46%` vs `70.01%`) and one-to-one matched helmet coverage by **+19.25 pp** (`78.39%` vs `59.14%`), halves count MAE (`6.49` vs `11.99`), and explicitly excludes `147` referee detections.
3. **Small-box dominance:** **`1,444 / 1,444` (100.0%)** of GT helmet boxes in `val` are `< 64 px` tall (vertical thirds: `367` top, `957` middle, `120` bottom).
4. **Over-counting bias in B0:** Even after excluding `147` `ref` boxes, `gridiron_b0` over-counts relative to on-field helmet GT (`over_count_rate_tol0 = 80.82%`, `count_bias = +4.79` boxes/frame) because real broadcast stills include sideline/bench personnel and non-target figures that the `Helmet-Sideline` drop policy removes from GT.
5. **Latency constraint:** On CPU-only hardware (`torch 2.15.0+cpu`), `gridiron_b0` at `imgsz=1280` averages `1,051.1 ms/frame` (median `1,105.6 ms`, p90 `1,265.1 ms`).

## 3. Go / No-Go Decision for Fine-Tuning

- **Full-body player replacement:** **NO-GO.** Set B has helmet head boxes only, not full-body player boxes. Training a replacement player detector on helmet boxes would corrupt footpoint homography.
- **Auxiliary 1-class helmet detector (`F1`):** **GO (Track H auxiliary scope).** Zero existing checkpoints detect NFL helmet head boxes directly (`mAP@0.50 <= 0.0007`). Training a CPU-limited 1-class YOLOv8n helmet detector (`src/detector/train_helmet_setb.py`, `epochs=8`, `imgsz=640`, `batch=16`, `seed=20270102`) on `train` (`413` imgs / `8,110` boxes) and evaluating on `val` (`73` imgs / `1,444` boxes) and locked `test_gold` pilot (`100` imgs / `1,976` boxes, **once**) provides a genuine real-broadcast helmet detector benchmark and optional secondary counter.
- **Layer D downstream coverage accuracy:** **NO-GO / UNMEASURABLE.** Set B contains zero coverage, blitz, shell, or pre-snap formation labels. The `13/22` (`59.09%`, Wilson 95% CI `39% to 77%`) synthetic-render pilot remains unchanged.
