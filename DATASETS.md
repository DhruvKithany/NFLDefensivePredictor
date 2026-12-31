# Datasets and Model Licenses

## 1. NFL Big Data Bowl 2025 (Kaggle Archive)
- Source: https://www.kaggle.com/datasets/ameau01/nfl-big-data-bowl-2025-archived-data
- Contents: 2022 NFL season weeks 1 to 9, 136 games, 16,124 plays, 10 Hz player tracking (`tracking_week_1.csv` through `tracking_week_9.csv`), play metadata (`plays.csv`), player roster (`players.csv`), and player-play assignments (`player_play.csv`).
- License / Rules: Kaggle competition archive, educational and non-commercial research use only. Raw and processed files are excluded from git via `.gitignore`.
- Usage: Used to build `data/processed/snapPositions.parquet`, train Phase 1 and Phase 2 LightGBM models, generate verified 11v11 sample images in `samples/`, and render Set A synthetic camera-perspective training/validation/test images (`data/rendered/`). Note: `samples/play_01..08` and rendered Set A frames are synthetic renders derived from competition coordinates, not the raw tracking data itself.

## 2. nflverse Play-by-Play (2022 to 2024)
- Source: `nfl_data_py` (`import_pbp_data([2022, 2023, 2024])`), 148,591 plays.
- License: Open-source MIT / CC-BY-4.0 (nflverse).
- Usage: Downloaded to `data/processed/nflversePlays.parquet` for cross-season situation reference.

## 3. NFL Health and Safety Helmet Assignment and NFL Impact Detection (Set B, Blocked)
- Slugs: `nfl-health-and-safety-helmet-assignment` and `nfl-impact-detection`.
- Status: Blocked with HTTP 403 Forbidden (competition rules must be accepted on Kaggle.com). Not downloaded; logged in `BLOCKERS.md`.

## 4. Pretrained Detector Weights and Libraries
- `ultralytics` (YOLOv8): AGPL-3.0 open-source license.
- `yolov8n.pt` (COCO pretrained weights): Ultralytics AGPL-3.0, used as initialization for Set A 2-class (`offense`, `defense`) fine-tuning.
- `lmarte17/gridiron-ai-football-detector` (Hugging Face): MIT license, trained on `boilermake-2025/presnaps-large-model` (CC BY 4.0), kept as an optional broadcast-domain detector.
