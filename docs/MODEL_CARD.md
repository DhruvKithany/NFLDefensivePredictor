# Model Card — DefensivePredictor

This document inventories every trained or external model artifact used by DefensivePredictor, including exact on-disk byte sizes verified in this workspace, training provenance, known failure modes, and licensing obligations.

## Artifact Inventory

| Artifact | Size (Bytes / MiB) | Git Status | Role & Architecture | License |
| --- | ---: | --- | --- | --- |
| `models/setA_detector.pt` | `6,464,234 B` (`6.16 MiB`) | gitignored | YOLOv8n 2-class detector (`offense`, `defense`) | AGPL-3.0 (Ultralytics) |
| `models/gridiron_yolov8.pt` | `52,035,979 B` (`49.63 MiB`) | gitignored | External broadcast player detector (`lmarte17/gridiron-ai-football-detector`) | MIT weights (data CC BY 4.0) |
| `models/fieldKeypoints.pt` | `1,071,245 B` (`1.02 MiB`) | gitignored | `FieldKeypointNet` 4-corner homography CNN (`264,872` trainable params) | Repository license pending. No reuse grant is stated for project-trained artifacts. / PyTorch BSD-3 |
| `models/phase1Bundle.joblib` | `3,150,774 B` (`3.00 MiB`) | tracked | LightGBM tabular Models A, B1, B2, B3, C | MIT (LightGBM) |
| `models/phase2Bundle.joblib` | `16,921,745 B` (`16.14 MiB`) | tracked | LightGBM spatial defense models (6 targets, `50` canonical features) | MIT (LightGBM) |
| `yolov8n.pt` (repo root) | `6,549,796 B` (`6.25 MiB`) | gitignored | Stock COCO pretrained weights — **training initialization only** | AGPL-3.0 (Ultralytics) |

> **Inference fallback rule:** Stock COCO `yolov8n.pt` (`6,549,796 B`) is used strictly to initialize fine-tuning runs. It must **never** be used as a silent runtime fallback during inference.

---

## Model Details

### 1. `models/setA_detector.pt`
- **Architecture:** Ultralytics YOLOv8n (`nc = 2`: `offense`, `defense`).
- **On-disk size:** `6,464,234 B` (`6.16 MiB`), gitignored.
- **Training data:** Synthetic rendered Set A (`1,000` train / `200` val / `200` test), strictly split by `gameId`.
- **Training configuration:** `imgsz = 480`, `6` epochs on CPU, `batch = 16`, seed `42`, initialized from COCO `yolov8n.pt`.
- **Reported Set A test metrics:** Precision `0.9399`, Recall `0.9277`, mAP@0.5 `0.9624`, mAP@0.5:0.95 `0.6902`.
- **Explicit limitation notice:** **`0.9624` mAP@0.5 is a synthetic renderer sanity check ONLY — NOT broadcast detection quality.** Set A renders flat geometric player rectangles with amodal ground-truth boxes and lacks crowds, referees, scorebugs, stadium shadows, motion blur from broadcast pans, and realistic occlusions.

### 2. `models/gridiron_yolov8.pt`
- **Source:** External Hugging Face checkpoint `lmarte17/gridiron-ai-football-detector`.
- **On-disk size:** `52,035,979 B` (`49.63 MiB`), gitignored.
- **Training dataset provenance:** Trained on `boilermake-2025/presnaps-large-model` (CC BY 4.0); model weights distributed under MIT.
- **Intended use:** Real broadcast fallback detector when `models/setA_detector.pt` is unavailable or produces lopsided / low-confidence detections. Class-name filtering explicitly drops `"ref"` detections.
- **Known limitations:**
  - Returns no offense/defense team label (`isOff = None`), so team assignment relies entirely on jersey color clustering in full CIE Lab `(L, a, b)` space.
  - Susceptible to broadcast overlays (scorebugs, chyrons, down-and-distance graphics) unless masked via `maskBroadcastOverlays()`.
  - Subject to domain shift across stadiums, turf lighting, and camera angles.

### 3. `models/fieldKeypoints.pt`
- **Architecture:** `FieldKeypointNet` (`264,872` trainable parameters): 4-layer ConvNet + BatchNorm + AdaptiveAvgPool + MLP predicting 4 canonical normalized field-window corner keypoints in `[0, 1]`.
- **On-disk size:** `1,071,245 B` (`1.02 MiB`), gitignored.
- **Training data:** Synthetic Set A (`1,000` train / `200` val), `12` epochs, SmoothL1 loss (`best val SmoothL1 = 0.00028`).
- **Intended use:** Fallback homography estimator invoked when fewer than `4` Hough yard lines are detected (`minLines: 4`).
- **Known limitation:** Trained purely on synthetic Set A projections; broadcast frames with heavy perspective distortion, crowd bleed, or occluded sidelines require Hough line geometry or future real-broadcast keypoint annotations.

### 4. `models/phase1Bundle.joblib`
- **Architecture:** LightGBM tabular ensemble comprising:
  - Model A: Run vs Pass classifier
  - Model B1: Man / Zone / Other classifier (dropbacks)
  - Model B2: 7-class Coverage classifier (dropbacks)
  - Model B3: Blitz (5+ rushers) classifier (dropbacks)
  - Model C: Expected EPA regressor
- **On-disk size:** `3,150,774 B` (`3.00 MiB`), tracked in Git.
- **Training data:** `15,959` non-kneel NFL Big Data Bowl 2025 plays across `136` games (`95 / 20 / 21` train / val / test game-level split, seed `42`).
- **Intended use:** Pre-snap situational baselines and play-value ranking using game state, clock pressure, and empirical Bayes team-shrunk tendencies.
- **Set B note (Part 17):** Neither `phase1Bundle.joblib` nor `phase2Bundle.joblib` was retrained on Kaggle Set B. Set B provides helmet localization boxes only, with zero coverage, blitz, or shell labels. See [COVERAGE_LABEL_ONTOLOGY.md](COVERAGE_LABEL_ONTOLOGY.md) and [SET_B_DATA_CARD.md](SET_B_DATA_CARD.md).

### 5. `models/phase2Bundle.joblib`
- **Architecture:** LightGBM spatial defense models covering 6 targets: Shell (3-class), Man/Zone (3-class), Coverage (7-class), Blitz (2-class), Run Box (3-class), and Run Front (3-class).
- **Input features:** `50` canonical pre-snap player-geometry features.
- **On-disk size:** `16,921,745 B` (`16.14 MiB`), tracked in Git.
- **Robustness augmentation:** Gaussian position noise `σ = 1.4 yd`, far-field dropout `p = 0.20` beyond `16+ yd`, and LOS-area occlusion dropout `p = 0.25`.
- **Known limitation:** Trained on tracking coordinates with simulated detection noise; unmodeled systematic homography skew or jersey-swap misclassifications from the vision front-end will still degrade downstream accuracy.

---

## License Posture

No repository license has been granted yet. Public visibility does not grant reuse rights.

- **AGPL-3.0 obligations (Ultralytics YOLOv8):** `models/setA_detector.pt`, `yolov8n.pt`, and the `ultralytics` inference runtime carry **AGPL-3.0** obligations. Any networked SaaS deployment or redistributed binary using Ultralytics weights or runtime must either comply with AGPL-3.0 source-disclosure terms or hold a commercial Ultralytics license.
- **External weights (`models/gridiron_yolov8.pt`):** Weights are MIT-licensed and trained on CC BY 4.0 data (`boilermake-2025/presnaps-large-model`), though executing them via the Ultralytics runtime still invokes AGPL-3.0 obligations.
- **Future permissive swap:** For commercial or permissively licensed deployment without AGPL-3.0 copyleft, replace the Ultralytics YOLOv8 detector/runtime with a permissively licensed architecture such as **RF-DETR**, **RT-DETR**, or **YOLOX**.

---

## Related Documentation
- [VISION_NOTES.md](VISION_NOTES.md) — Detection, clustering, overlay masking, and telemetry notes
- [samples_real/rights.csv](samples_real/rights.csv) — Provenance and usage rights for real broadcast sample frames
- [../RESULTS.md](../RESULTS.md) — Quantitative evaluation metrics and planned ablation protocol
