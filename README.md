# NFL Pre-Snap Defensive Predictor

An end-to-end Python pipeline and FastAPI web application that takes a pre-snap field image and game situation, detects players and yard lines, projects detections onto field coordinates via homography, predicts defensive alignment and coverage probabilities, predicts run vs pass, and ranks offensive play types by expected EPA.

## Architecture

1. **Data Pipeline (`src/dataDownload.py`, `src/snapBuilder.py`)**:
   Downloads the Kaggle Big Data Bowl 2025 archive (2022 NFL season, weeks 1 to 9, 136 games, 16,124 plays) and nflverse play-by-play data (2022 to 2024, 148,591 plays). Extracts snap-frame player tracking coordinates (`frameType == SNAP` or `event == ball_snap`) into `data/processed/snapPositions.parquet` (370,852 rows).
2. **Phase 1 Tabular Models (`src/phase1Features.py`, `src/phase1Train.py`)**:
   Game-level train/val/test split (70%/15%/15%) with empirical Bayes shrinkage (`m = 30.0`) on defensive team tendencies fit strictly on the training split, plus quarter, half-clock, two-minute warning, end-of-half/game, and clock-pressure features. LightGBM models predict run vs pass (Model A: 76.74% acc, 0.4770 LL, 0.0081 ECE), dropback man/zone (73.86%), coverage type (38.53%), and blitz (72.69%), and expected EPA by offensive play type (Model C: 1.3689 RMSE).
3. **Phase 2 Position-Based Defense Models (`src/phase2Features.py`, `src/phase2Train.py`)**:
   Normalizes play direction and centers coordinates on the ball at the snap. Groups offensive and defensive linemen and sorts skill/LB/DB slots in a canonical order. Trains LightGBM classifiers for shell (70.93% clean acc, 0.6028 LL), man/zone (80.05%, 0.4817 LL), coverage type (50.78%, 1.2619 LL), blitz (76.99%, 0.4764 LL), run box count, and run front (noisy-test LL cut from 9.2983 to 0.8765), with Gaussian position noise (`std = 1.4` yds), far-field dropout (`p = 0.20` beyond 16 yds), and LOS occlusion dropout (`p = 0.25`).
4. **Phase 3 Vision Pipeline (`src/phase3Vision.py`, `src/pipeline/`)**:
   Modular inference pipeline (`ingest`, `detect`, `fieldMap`, `formation`, `defense`, `recommend`, `explain`) using `setA_detector.pt` (2-class YOLOv8n with tiled recovery and `gridiron_yolov8.pt` fallback), HSV + Hough yard-line / `FieldKeypointNet` / optional manual 4-point calibration homography, Lab jersey-color team clustering, and empirical Set A mapping error bands loaded from `models/visionEvalMetrics.json`.
5. **Phase 4 Integration and Web App (`src/predictorPipeline.py`, `app/server.py`, `web/`)**:
   Chains image -> detections -> field coordinates -> Phase 2 defensive probabilities -> Phase 1 run/pass and marginalized Model C expected EPA with uncertainty, served via FastAPI (`app/server.py`) and a dependency-free HTML/CSS/JS frontend (`web/`). The retired Streamlit prototype is preserved at `legacy/app.py`.

## Data

Raw tracking and play files are excluded from this repository (archive and educational use only). Download the dataset from Kaggle:
https://www.kaggle.com/datasets/ameau01/nfl-big-data-bowl-2025-archived-data

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
uvicorn app.server:app --host 0.0.0.0 --port 8000
```

Run tests (24 passing):

```bash
python -m pytest -q
```

## Results Summary

See [RESULTS.md](RESULTS.md) for full test-set metrics, baselines, and calibration numbers, [VISION_NOTES.md](VISION_NOTES.md) for Set A detector and keypoint training details, [DATASETS.md](DATASETS.md) for data sources and licenses, and [UI_NOTES.md](UI_NOTES.md) for frontend architecture notes.

## Screenshots

Light mode (`1440px` desktop):

![Light mode desktop](docs/screenshots/light_1440.png)

Dark mode (`1440px` desktop):

![Dark mode desktop](docs/screenshots/dark_1440.png)

Mobile (`390px`):

![Light mode mobile](docs/screenshots/light_390.png)

## Limitations and Future Work

- Set B Kaggle video datasets (`nfl-health-and-safety-helmet-assignment`, `nfl-impact-detection`) remain blocked on rules acceptance (see [BLOCKERS.md](BLOCKERS.md)); only one real broadcast practice image has been spot-checked (`11` offense / `11` defense detected).
- Observational play-calling data has selection bias, so Model C expected EPA rankings are heuristics rather than causal treatment effects.
- Future work: annotate real All-22 / broadcast frames, fine-tune the detector on NFL broadcast footage, evaluate manual 4-point calibration error quantitatively, and incorporate causal or propensity-weighted play-value estimators.
