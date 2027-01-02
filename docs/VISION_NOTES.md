# Vision Notes

## Models & Provenance

For exact on-disk artifact sizes, training splits, limitations, and license obligations (AGPL-3.0 vs permissive swap candidates), see [MODEL_CARD.md](MODEL_CARD.md). For real broadcast frame provenance and usage rights, see [samples_real/rights.csv](samples_real/rights.csv).

1. **2-Class Player Detector (`models/setA_detector.pt`)**:
   - Architecture: YOLOv8n (`nc = 2`, classes `offense` and `defense`), initialized from pretrained COCO `yolov8n.pt` (training initialization only — never a silent inference fallback).
   - Training Data: Set A rendered dataset (`data/rendered/`), 1,000 train / 200 val / 200 test images split strictly by `gameId` from 15,936 verified 11v11 plays in `data/processed/snapPositions.parquet`.
   - Augmentations: Random camera homographies (sideline high, sideline low, oblique, end zone), turf color and mowing stripes, lighting shifts, random jersey/helmet colors, motion blur, and JPEG compression (quality 55 to 95).
   - Training Config: 6 epochs, `imgsz = 480`, `batch = 16`, CPU, seed `42`.
   - Held-out Set A Test Metrics: `precision = 0.9399`, `recall = 0.9277`, `mAP50 = 0.9624`, `mAP50-95 = 0.6902`.
   - **Important:** `0.9624` mAP@0.5 is a synthetic renderer sanity check only and is **not** broadcast detection quality.

2. **Field Keypoint Model (`models/fieldKeypoints.pt`)**:
   - Architecture: `FieldKeypointNet` (`264,872` trainable parameters: 4-layer ConvNet + BatchNorm + AdaptiveAvgPool + MLP predicting 4 canonical field-window corner keypoints in `[0, 1]`).
   - Training Data: `data/rendered/keypoints_train.json` (1,000 train / 200 val), 12 epochs, SmoothL1 loss (`best val SmoothL1 = 0.00028`).
   - Fallback trigger: Used when fewer than `4` Hough yard lines are detected.
   - Mapping Error (37 evaluated Set A test plays, post-`78dd6b7`): mean `2.877` yards, 90th percentile `6.312` yards (superseded pre-`78dd6b7` baseline on 38 plays: mean `8.525` yards, p90 `19.471` yards).

3. **Real Footage (Set B) Status (updated 2027-01-02)**:
   - Historical note: Set B was blocked by HTTP 403 before 2027-01-02 because Kaggle competition rules had not been accepted. Owner accepted both rules pages on 2027-01-02, after which Kaggle CLI access succeeded. Access does not grant redistribution rights; raw Set B data and weights remain local and gitignored.
   - Set B provides **helmet bounding boxes only (Track H)**, not full-body player boxes or coverage labels. See [SET_B_DATA_CARD.md](SET_B_DATA_CARD.md) and [DATA_RIGHTS_SET_B.md](DATA_RIGHTS_SET_B.md).
   - On `docs/samples_real/real_broadcast_practice.jpg` (`1024x574`), `gridiron_yolov8.pt` fallback + jersey clustering detected `11 offense, 11 defense` (`exact11v11 = True`, improved from superseded pre-`78dd6b7` `8 offense, 9 defense`).
   - Additional owner-provided FOX NFL `TEN @ LV` (`2026-12-27`) frames are cataloged in [samples_real/rights.csv](samples_real/rights.csv).

## Detection, Clustering & Overlay Hardening

- **Full-Lab `(L, a, b)` Jersey Clustering & Normalized Margin**: Team assignment clusters player torso crops across all three CIE Lab channels `(L, a, b)` rather than only chromaticity `(a, b)`, improving separation between light/white and dark jerseys under variable stadium lighting. Each detection reports a normalized cluster separation margin summarized by `teamMarginMean` and `teamLowMarginCount` to flag ambiguous team assignments.
- **Broadcast Overlay Masking (`maskBroadcastOverlays()`)**: Masks static broadcast UI regions (scorebugs, chyrons, down-and-distance banners) before detection/filtering so overlaid text and graphics do not produce phantom player boxes or skew jersey cluster centroids.
- **Class-Aware NMS (`nmsIou: 0.55`)**: Uses class-aware non-maximum suppression at `nmsIou: 0.55` to suppress duplicate overlapping boxes for the same class without prematurely discarding tightly stacked opposing linemen.
- **Config-Driven Thresholds (`config.yaml`)**: Detection, recovery, NMS, clustering, and quality-gate thresholds are centralized in `config.yaml` (`phase3` section) rather than hardcoded across pipeline modules.
- **Pipeline Telemetry (`stageUsed`, `qualityGate`, `modelIdentity`)**: Vision outputs surface explicit diagnostic fields:
  - `stageUsed`: Identifies which detection/mapping branch actually ran (primary Set A detector, broadcast fallback, or color-contour fallback).
  - `qualityGate`: Records whether detections passed player-count, balance, and confidence checks before downstream Phase 2 inference.
  - `modelIdentity`: Names the exact model artifact filename (or fallback identifier) that generated the boxes.

## Pipeline Structure

- `src/pipeline/ingest.py`: Image decoding and dimension checks.
- `src/pipeline/detect.py`: 2-class YOLO detection with 2x2 tiled recovery, lower-confidence pass (`0.14`), class-aware NMS (`nmsIou: 0.55`), `maskBroadcastOverlays()`, broadcast fallback (`gridiron_yolov8.pt`, dropping `"ref"`), and `stageUsed` / `qualityGate` / `modelIdentity` telemetry. Never invents players; flags any count != 11 and 11.
- `src/pipeline/fieldMap.py`: Keypoint-net / Hough-line homography estimation and field coordinate normalization.
- `src/pipeline/formation.py`: Position feature extraction and optional scorebug OCR.
- `src/pipeline/defense.py`: Phase 2 defensive look inference with per-target confidences.
- `src/pipeline/recommend.py`: Phase 1 run/pass and marginalized Model C play-value ranking.
