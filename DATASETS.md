# Datasets and Model Licenses

No repository license has been granted yet. Public visibility does not grant reuse rights.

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
- Status: Blocked with HTTP 403 Forbidden (competition rules must be accepted on Kaggle.com). Not downloaded.

## 4. Real FOX NFL Broadcast Spot-Check Frames (TEN @ LV, Dec 27, 2026)
- Game: **Tennessee Titans at Las Vegas Raiders**, Sunday, December 27, 2026, Allegiant Stadium. Final: **LV 16, TEN 10**.
- Provenance: Broadcast still frames verified against public play-by-play summaries (ESPN / Pro-Football-Reference / NFL game summaries). Not used for model training or fine-tuning.
- Frames & verified play outcomes (all 3 detect `11` vs `11` via `gridiron_yolov8.pt` fallback + `hough-lines`; unretouched outputs, some jersey-clustering swaps remain):
  - `ten_lv_3rd_and_6.jpg`: Q2 8:58, TEN ball, 3rd & 6 at **LV 46** (TEN 0, LV 10) — Cam Ward sacked by Adam Butler for -7 yds (`4th & 13 at TEN 47`). Coverage/blitz not publicly charted.
  - `ten_lv_3rd_and_1.jpg`: Q1 12:46, LV ball, 3rd & 1 at **TEN 39** (TEN 0, LV 0) — Ashton Jeanty rush up the middle for 12 yds (`1st & 10 at TEN 27`). Run play; front not charted.
  - `ten_lv_1st_and_10.jpg`: Q1 12:09, LV ball, 1st & 10 at **TEN 27** (TEN 0, LV 0) — Ashton Jeanty wildcat direct snap right end for -2 yds (`2nd & 12 at TEN 29`). Run play; front not charted.
- Permissions / redistribution note: Broadcast footage copyright remains with the rights holders (NFL / FOX Sports). Public redistribution scope of these still frames is to be confirmed by the repository owner.

## 5. Pretrained Detector Weights and Libraries
- `ultralytics` (YOLOv8): AGPL-3.0 open-source license.
- `yolov8n.pt` (COCO pretrained weights): Ultralytics AGPL-3.0, used as initialization for Set A 2-class (`offense`, `defense`) fine-tuning.
- `lmarte17/gridiron-ai-football-detector` (Hugging Face): MIT license, trained on `boilermake-2025/presnaps-large-model` (CC BY 4.0), kept as an optional broadcast-domain detector.
