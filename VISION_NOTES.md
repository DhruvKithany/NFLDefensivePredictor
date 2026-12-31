# Vision Notes

## Models Trained

1. **2-Class Player Detector (`models/setA_detector.pt`)**:
   - Architecture: YOLOv8n (`nc = 2`, classes `offense` and `defense`), initialized from pretrained `yolov8n.pt`.
   - Training Data: Set A rendered dataset (`data/rendered/`), 1,000 train / 200 val / 200 test images split strictly by `gameId` from 15,936 verified 11v11 plays in `data/processed/snapPositions.parquet`.
   - Augmentations: Random camera homographies (sideline high, sideline low, oblique, end zone), turf color and mowing stripes, lighting shifts, random jersey/helmet colors, motion blur, and JPEG compression (quality 55 to 95).
   - Training Config: 6 epochs, `imgsz = 480`, `batch = 16`, CPU, seed `42`.
   - Held-out Set A Test Metrics: `precision = 0.9399`, `recall = 0.9277`, `mAP50 = 0.9624`, `mAP50-95 = 0.6902`.

2. **Field Keypoint Model (`models/fieldKeypoints.pt`)**:
   - Architecture: `FieldKeypointNet` (4-layer ConvNet + BatchNorm + AdaptiveAvgPool + MLP predicting 4 canonical field-window corner keypoints in `[0, 1]`).
   - Training Data: `data/rendered/keypoints_train.json` (1,000 train / 200 val), 12 epochs, SmoothL1 loss (`best val SmoothL1 = 0.00028`).
   - Mapping Error (37 evaluated Set A test plays, post-`41bbfca`): mean `2.877` yards, 90th percentile `6.312` yards (pre-`41bbfca` baseline on 38 plays: mean `8.525` yards, p90 `19.471` yards).

3. **Real Footage (Set B) Status**:
   - `nfl-health-and-safety-helmet-assignment` and `nfl-impact-detection` returned HTTP 403 Forbidden from Kaggle (competition rules not accepted). Logged in `BLOCKERS.md`.
   - On the single real broadcast image (`docs/samples_real/real_broadcast_practice.jpg`), `gridiron_yolov8.pt` fallback + Lab `a/b` jersey clustering detected `11 offense, 11 defense` (`exact11v11 = True`, improved from `8 offense, 9 defense` pre-`41bbfca`).

## Pipeline Structure

- `src/pipeline/ingest.py`: Image decoding and dimension checks.
- `src/pipeline/detect.py`: 2-class YOLO detection with 2x2 tiled recovery, lower-confidence pass (`0.16`), tuned NMS (`iou = 0.45`), and broadcast fallback. Never invents players; flags any count != 11 and 11.
- `src/pipeline/track.py`: Video tracking interface for 10 Hz clips (stubbed while Set B video is blocked).
- `src/pipeline/fieldMap.py`: Keypoint-net / Hough-line homography estimation and field coordinate normalization.
- `src/pipeline/formation.py`: Position feature extraction and optional scorebug OCR.
- `src/pipeline/defense.py`: Phase 2 defensive look inference with per-target confidences.
- `src/pipeline/recommend.py`: Phase 1 run/pass and marginalized Model C play-value ranking.
