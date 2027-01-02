# Set B Detector Benchmark and Fine-Tune Report (Part 17)

Date: 2027-01-02
Verdict: **BENCHMARK-ONLY / NO-SHIP** (incumbent broadcast detector remains `gridiron_yolov8.pt`; auxiliary 1-class helmet model `F1` kept local as experimental artifact)
Source artifact: [../models/setBDetectorMetrics.json](../models/setBDetectorMetrics.json)
Registry: [../models/detector_registry.json](../models/detector_registry.json)

## 1. Track and Label Policy

- **Track:** **Track H (helmet bounding boxes only, NOT full-body player boxes)**.
- **Competitions:** `nfl-health-and-safety-helmet-assignment` and `nfl-impact-detection` (shared byte-identical `image_labels.csv`, SHA-256 `31e5cccfe03dde8b...`).
- **Label policy (`set_b_helmet_v1`):** `Helmet`, `Helmet-Blurred`, `Helmet-Difficult`, `Helmet-Partial` kept as class 0 (`helmet`); `Helmet-Sideline` dropped (1,203 boxes). Boxes `< 4x4 px` dropped (7 boxes).
- **Split (`group_hash_sha256_v1`, seed `20270102`, play-grouped by `nfl_kaggle_helmet|<gameKey>|<playID>`):**
  - `train`: `413` images, `8,110` boxes, `361` groups
  - `val`: `73` images, `1,444` boxes, `60` groups
  - `test_gold` (**pilot split**, below 500 image / 5,000 box full-gold minimum): `100` images, `1,976` boxes, `83` groups (manifest SHA-256 prefix `1ea9b55ae08256a7`)
- **Leakage checks:** `0` group, `0` SHA-256, `0` filename, and `0` duplicate-cluster overlaps across splits.

## 2. Locked `test_gold` Pilot Results (`n=100` images, `1,976` helmet boxes, `83` play groups)

Every arm touched `test_gold` **exactly once** (recorded in `reports/detector/locked_test_touches.log`).

| Arm | Geometry | `imgsz` / `conf` / `iou` | `P` | `R` | `F1` | `mAP@0.5` | `mAP@0.5:0.95` | Center-Inside (1-to-1) | `FP/img` | Count MAE / Bias | Latency Mean (CPU) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | ---: |
| **B0 `gridiron_b0`** | Body vs Helmet (mismatch) | `1280` / `0.16` / `0.62` | 0.0017 | 0.0020 | 0.0019 | 0.0000 | 0.0046 | **83.76%** (`76.47%`) | 23.33 | 5.83 / +3.61 (`177` ref excl.) | 1,122.8 ms |
| **B4 `coco_b4`** | Body vs Helmet (mismatch) | `640` / `0.25` / default | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0038 | 70.34% (`60.68%`) | 24.90 | 11.44 / +5.14 | 238.0 ms |
| **B3 `setA_b3`** | Body vs Helmet (mismatch) | `480` / `0.25` / default | 0.0092 | 0.0405 | 0.0151 | 0.0028 | 0.0392 | 59.92% (`56.83%`) | 85.74 | 66.78 / +66.78 (`8,654` preds) | 61.8 ms |
| **F1 `helmet_setb`** | **Helmet vs Helmet** | `640` / `0.25` / `0.50` | **0.7260** | **0.5982** | **0.6559** | **0.5501** | **0.2285** | 70.60% (`69.69%`) | **4.46** | **4.86 / -3.48** | **84.1 ms** |

Notes:
- **Zero em dashes**; plain hyphens only.
- `B0`/`B3`/`B4` IoU@0.50 mAP is near zero because full-body boxes are ~4x to 8x taller than helmet boxes. **Center-inside-body-box rate** is the fair diagnostic for body-box detectors against helmet GT.
- `B3` (`setA_detector.pt`, `0.9624` mAP@0.5 on rendered synthetic Set A) emits `8,654` detections across `100` real frames (`85.74` FP/img, count bias `+66.78`), proving empirically why synthetic Set A mAP cannot be quoted as broadcast quality.
- `F1` (`setb_helmet_yolov8n.pt`, 8 epochs on CPU, `1,115s`, weights SHA-256 `8fd5e18dd027...`) achieved `0.548` mAP@0.5 at Ultralytics default `conf=0.001` on `val` and `0.4820` (`val`) / `0.5501` (`test_gold` pilot) at validation-selected `conf=0.25` using our pure COCO 101-point evaluator.

### Validation Confidence Sweep (`val`, n=73, 1,444 helmet boxes)

| `conf` | `P` | `R` | `F1` | `mAP@0.5` | `mAP@0.5:0.95` | `FP/img` | `exact22_helmets` | MAE / Bias |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0.15 | 0.5368 | 0.5963 | 0.5650 | 0.5191 | 0.2056 | 10.18 | 6.67% | 4.58 / +2.19 |
| 0.20 | 0.6212 | 0.5679 | 0.5933 | 0.5015 | 0.2003 | 6.85 | 10.00% | 4.52 / -1.70 |
| **0.25 (selected)** | **0.6831** | **0.5360** | **0.6007** | **0.4820** | **0.1940** | **4.92** | **3.33%** | **6.26 / -4.26** |
| 0.30 | 0.7383 | 0.5042 | 0.5992 | 0.4608 | 0.1886 | 3.53 | 0.00% | 7.92 / -6.27 |
| 0.35 | 0.7960 | 0.4730 | 0.5934 | 0.4381 | 0.1821 | 2.40 | 0.00% | 9.34 / -8.03 |

### Read-Only Broadcast Cross-Check (F1 `helmet_setb`, `conf=0.25`, `imgsz=640`, `iou=0.50`)

- `ten_lv_3rd_and_6.jpg`: `16` helmets (`meanConf = 0.5794`)
- `ten_lv_3rd_and_1.jpg`: `20` helmets (`meanConf = 0.6359`)
- `ten_lv_1st_and_10.jpg`: `17` helmets (`meanConf = 0.5521`)
- `real_broadcast_practice.jpg`: `15` helmets (`meanConf = 0.5588`)

## 3. Track H Ship Gates (Fragment 02 Section 24.2)

| Gate | Threshold | Observed (`test_gold` pilot) | Status |
| --- | --- | --- | --- |
| Helmet recall @ IoU 0.50 | `>= 0.95` | `0.5982` | **FAIL** |
| FP per frame | `<= 1.0` | `4.46` | **FAIL** |
| `exact22_helmets_rate` | `>= 0.80` | `0.0303` (`1/33`, Wilson 95% CI `0.54% to 15.32%`) | **FAIL** |
| Full-body player replacement | N/A (Track H helmet-only) | Not valid | **NO-SHIP** |
| License / redistribution review | Cleared | `not_published_pending_terms_review` | **LOCAL ONLY** |

## 4. Next Experiment (No Test-Set Tuning)

On a GPU host (free Colab/Kaggle T4), acquire the full `9,930` deduplicated stills (`1,542` `test_gold` images / `27,767` boxes), train `YOLOv8s`/`YOLOv8m` at `imgsz=1280` for 40 to 60 epochs with cosine decay and `close_mosaic=10`, and evaluate on the full gold split. Never extrapolate this 8-epoch CPU-limited pilot result to full-dataset performance.

## 5. Rollback State

- Production/default broadcast detector was **never switched**: `gridiron_yolov8.pt` remains the incumbent.
- Recorded visualizer remains untouched at `part16-3ee5715576d9` (`dataSha256 = d43ff7e8fd68`).
- Safe revert target if any Part 17 artifact needs rollback: `c5245b2`.
