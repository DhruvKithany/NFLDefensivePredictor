# NFL Pre-Snap Defensive Predictor

An end-to-end Python pipeline and Streamlit application that takes a pre-snap field image and game situation, detects players and yard lines, projects detections onto field coordinates via homography, predicts defensive alignment and coverage probabilities, predicts run vs pass, and ranks offensive play types by expected EPA.

## Architecture

1. **Data Pipeline (`src/dataDownload.py`, `src/snapBuilder.py`)**:
   Downloads the Kaggle Big Data Bowl 2025 archive (2022 NFL season, weeks 1 to 9, 136 games, 16,124 plays) and nflverse play-by-play data (2022 to 2024, 148,591 plays). Extracts snap-frame player tracking coordinates (`frameType == SNAP` or `event == ball_snap`) into `data/processed/snapPositions.parquet` (370,852 rows).
2. **Phase 1 Tabular Models (`src/phase1Features.py`, `src/phase1Train.py`)**:
   Game-level train/val/test split (70%/15%/15%) with empirical Bayes shrinkage (`m = 30.0`) on defensive team tendencies fit strictly on the training split. LightGBM models predict run vs pass (Model A), dropback man/zone, coverage type, and blitz (Model B), and expected EPA by offensive play type (Model C).
3. **Phase 2 Position-Based Defense Models (`src/phase2Features.py`, `src/phase2Train.py`)**:
   Normalizes play direction and centers coordinates on the ball at the snap. Groups offensive and defensive linemen and sorts skill/LB/DB slots in a canonical order. Trains LightGBM classifiers for shell, man/zone, coverage type, blitz, run box count, and run front, with and without Gaussian position noise (`std = 0.6` yards) and far-field player dropout (`p = 0.15` beyond 18 yards).
4. **Phase 3 Vision Pipeline (`src/phase3Vision.py`, `src/phase3Run.py`)**:
   Detects yard lines and sidelines with HSV masking and HoughLinesP, estimates a RANSAC homography to field coordinates, detects players with YOLOv8n (with a color-contour fallback for synthetic top-down renders), clusters offense vs defense by Lab jersey color, and rejects frames with too few lines or players.
5. **Phase 4 Integration and App (`src/predictorPipeline.py`, `app.py`)**:
   Chains image -> detections -> field coordinates -> Phase 2 defensive probabilities -> Phase 1 run/pass and marginalized Model C expected EPA with uncertainty, served in a Streamlit UI.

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

- Real broadcast TV frames have not been tested; Phase 3 was validated on synthetic field renders generated from `snapPositions.parquet`.
- Observational play-calling data has selection bias, so Model C expected EPA rankings are heuristics rather than causal treatment effects.
- Future work: annotate real All-22 / broadcast frames, fine-tune the detector on NFL broadcast footage, and incorporate causal or propensity-weighted play-value estimators.
