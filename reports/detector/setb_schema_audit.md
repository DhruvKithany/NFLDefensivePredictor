# Kaggle Set B Schema Audit (Part 17)

Date: 2027-01-02
Starting commit: `c5245b2` (branch `part17/setb-integration`)
Track declaration: **Track H (helmet boxes only, NOT full-body player boxes)**

## 1. Verified Source CSV Inventory

All files remain local and gitignored under `data/raw/kaggle/`. No raw rows or frames are committed.

| Competition | File | Bytes | SHA-256 (prefix) | Rows | Unique Units |
| --- | --- | ---: | --- | ---: | --- |
| `nfl-health-and-safety-helmet-assignment` | `image_labels.csv` | 11,328,908 | `31e5cccfe03dde8b` | 193,736 | 9,947 images (4,958 Sideline, 4,989 Endzone) |
| `nfl-impact-detection` | `image_labels.csv` | 11,328,908 | `31e5cccfe03dde8ba` | 193,736 | Identical byte-for-byte to Helmet Assignment |
| `nfl-health-and-safety-helmet-assignment` | `train_labels.csv` | 103,347,753 | `204ad18caf62c1ba` | 952,087 | 50 games, 60 plays, 120 videos, 52,142 frames |
| `nfl-impact-detection` | `train_labels.csv` | 69,174,554 | `34872c9417b24a9a` | 983,885 | 50 games, 60 plays, 120 videos, 52,142 frames |

Cross-competition duplication proof: `image_labels.csv` full SHA-256 matches identically across both competitions (`31e5cccfe03dde8ba71addd4ce414449a2a10e07a149b6ef89b0044a95918c42`). The two competitions must not be double-counted as separate still datasets.

## 2. Exact Answers to Fragment 02 Section 6 Questions

1. **What does one row represent?** One helmet bounding box in one still image (`image_labels.csv`) or one video frame (`train_labels.csv`).
2. **Box columns:** `left`, `width`, `top`, `height` in absolute pixels, origin at top-left. Zero negative/zero `width` or `height` rows and zero nulls in all 4 CSVs (`bad_wh=0`).
3. **Distinct label values:**
   - `image_labels.csv` (5 classes): `Helmet` (129,764), `Helmet-Blurred` (33,544), `Helmet-Sideline` (15,037), `Helmet-Partial` (8,814), `Helmet-Difficult` (6,577).
   - `train_labels.csv` (196 distinct identity strings): home/visitor jersey identities such as `H98`, `V55`, `H72`; Impact Detection includes sideline placeholders `V00` (19,414) and `H00` (17,322).
4. **Frame identity and view:** Still image filenames follow `<gameKey>_<playID>_<View>_frame<N>.jpg`. Video tables carry explicit `gameKey`, `playID`, `view`, `video`, `frame`. Across `image_labels.csv`: 635 unique games, 7,361 unique plays (7,357 plays / 9,930 images after excluding 17 sideline-only images).
5. **Team information:** `image_labels.csv` has **no team label** (only helmet visibility category). Team assignment accuracy is therefore **not measurable** from Set B stills. Video `train_labels.csv` carries `H`/`V` prefixes for home/visitor identity, not uniform colors.
6. **Boxes-per-frame distribution (raw, before excluding sideline):**
   - `image_labels.csv`: min 1, p10 11, p25 15, median 19, p75 22, p90 29, max 74 (`1,745 / 9,947` frames have exactly 22 raw boxes).
   - Helmet Assignment `train_labels.csv`: min 1, p10 14, p25 17, median 19, p75 21, p90 22, max 23 (`9,125 / 52,142` exact 22).
   - Impact Detection `train_labels.csv`: min 1, p10 15, p25 17, median 19, p75 21, p90 22, max 43 (`8,500 / 52,142` exact 22).
7. **Data anomalies observed:**
   - Impact Detection `impactType` contains a lowercase typo: `'shoulder': 2` alongside `'Shoulder': 346`.
   - Impact Detection `visibility` has `0.0` (163), `1.0` (545), `2.0` (815), `3.0` (768), and `NaN` (981,594 non-impact rows).
   - All `image_labels.csv` boxes have zero nulls and positive width/height; final bounds validation runs in `scripts/kaggle_set_b_convert.py`.
8. **Image format and downstream scope:** Set B provides **helmet boxes only**, with **zero defensive coverage labels**, **zero blitz labels**, **zero pre-snap formation labels**, and **no confirmed pre-snap timing flag** in `image_labels.csv`.
9. **Temporal adjacency:** Video rows are consecutive ~59.94 fps frames, and stills encode `gameKey_playID`. Splitting must group by `gameKey` (or `gameKey|playID`), never randomly by frame.

## 3. Implications for Benchmark Track & Downstream Layer D

- **Benchmark track:** **Track H (helmet boxes only)**. Full-body player detectors (`gridiron_yolov8.pt`, `yolov8n.pt`, `setA_detector.pt`) are evaluated on Set B stills as a **geometry-mismatched diagnostic** reporting helmet recall at IoU 0.10/0.25/0.50 and **center-inside-body-box rate** (share of GT helmet centers inside predicted player body boxes).
- **Helmet fine-tune scope:** A 1-class YOLOv8n helmet detector is an **auxiliary helmet counter/cross-check**, NOT a drop-in replacement for full-body player detection or footpoint homography projection.
- **Layer D downstream coverage accuracy:** **BLOCKED / UNMEASURABLE from Set B alone.** Zero coverage, shell, man/zone, or blitz labels exist in either competition. The existing synthetic-render vision pilot (`13/22` = `59.09%`, Wilson 95% CI `39% to 77%`) must remain unchanged and explicitly labeled.
