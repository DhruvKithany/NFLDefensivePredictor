# Summary

## What Works

- **Data Ingestion and Verification (`src/dataDownload.py`, `src/dataVerify.py`, `src/snapBuilder.py`)**: Downloaded Kaggle BDB 2025 (136 games, 16,124 plays, 9 tracking weeks) and nflverse 2022 to 2024 (148,591 plays), verified schemas and null rates, and built `data/processed/snapPositions.parquet` (370,852 snap-frame rows).
- **Phase 1 Tabular Models (`src/phase1Train.py`)**: Trained and saved LightGBM models for run/pass (77.05% acc), dropback man/zone (73.79% acc), 7-class coverage (39.18% acc), blitz (72.49% acc, 0.5497 log loss), and expected EPA (1.3701 RMSE).
- **Phase 2 Position-Based Models (`src/phase2Train.py`)**: Trained and saved LightGBM models using normalized snap coordinates with and without noise/dropout augmentation, reaching 80.90% man/zone acc, 72.10% shell acc, 51.69% coverage acc, and 77.77% blitz acc on clean test games.
- **Phase 3 Vision Pipeline (`src/phase3Vision.py`, `src/phase3Run.py`)**: Implemented HSV + Hough yard-line homography, YOLOv8n player detection with synthetic color-contour fallback, Lab jersey-color KMeans clustering, and debug overlays (5/5 synthetic plays succeeded; blank failure case rejected).
- **Phase 4 App and Packaging (`src/predictorPipeline.py`, `app.py`, `Dockerfile`, `run_app.sh`)**: Integrated end-to-end inference, Streamlit UI with selection-bias disclaimer, and verified `streamlit run app.py` returns HTTP 200.
- **Tests (`tests/`)**: All 14 pytest tests pass across data loaders, feature builders, homography math, and end-to-end prediction.

## What Is Stubbed or Blocked

- **Real Broadcast Frames**: No real broadcast or All-22 images were present in `samples/`, so Phase 3 was validated on synthetic renders from `snapPositions.parquet` using the color-contour fallback when YOLOv8n did not fire on 2D shapes.
- **nflverse Participation Table**: `nfl_data_py` v0.3.2 has no `import_participation_data` attribute, so `nflversePlays.parquet` contains the 26 core play-by-play columns.
- **GitHub CLI (`gh`)**: Not installed locally; commits were pushed directly to `origin main` via `git push`.

## Exact Commands to Run the App

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Or via Docker:

```bash
docker build -t nfl-defensive-predictor .
docker run -p 8501:8501 nfl-defensive-predictor
```

## Top 5 Next Steps

1. Collect and label 50 to 100 real All-22 and broadcast pre-snap screenshots to test and calibrate YOLOv8n and homography line detection on real camera angles.
2. Fine-tune YOLOv8n or RT-DETR on broadcast football player bounding boxes to eliminate reliance on the synthetic contour fallback.
3. Add perspective-aware yard-line number OCR (or hash-mark spacing) to anchor absolute field coordinates on zoomed broadcast shots.
4. Incorporate propensity-score weighting or doubly robust estimation in Model C to reduce play-calling selection bias in EPA rankings.
5. Expand nflverse integration using direct Parquet downloads from nflverse-data releases for 2023 to 2024 participation and defensive personnel fields.
