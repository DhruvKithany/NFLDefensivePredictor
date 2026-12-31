# Summary

> **Snapshot note (2026-12-31):** Milestone summary superseded by [RESULTS.md](RESULTS.md) and the on-disk JSONs in `models/`.

## What Works

- **Data Ingestion and Verification (`src/dataDownload.py`, `src/dataVerify.py`, `src/snapBuilder.py`)**: Downloaded Kaggle BDB 2025 (136 games, 16,124 plays, 9 tracking weeks) and nflverse 2022 to 2024 (148,591 plays), verified schemas and null rates, and built `data/processed/snapPositions.parquet` (370,852 snap-frame rows).
- **Phase 1 Tabular Models (`src/phase1Train.py`)**: Trained and saved LightGBM models with clock-pressure features (`bdbc461`) for run/pass (76.74% acc, 0.4770 LL, 0.0081 ECE), dropback man/zone (73.86% acc), 7-class coverage (38.53% acc), blitz (72.69% acc, 0.5458 LL), and expected EPA (1.3689 RMSE).
- **Phase 2 Position-Based Models (`src/phase2Train.py`)**: Trained and saved LightGBM models using normalized snap coordinates with noise/far-field/LOS-dropout augmentation (`41bbfca`), reaching 80.05% man/zone acc (0.4817 LL), 70.93% shell acc (0.6028 LL), 50.78% coverage acc (1.2619 LL), and 76.99% blitz acc (0.4764 LL) on clean test games, while cutting Run Front noisy-test log loss from 9.2983 to 0.8765.
- **Phase 3 Vision Pipeline (`src/phase3Vision.py`, `src/pipeline/`, `src/evaluateVisionAndDownstream.py`)**: Modular detection/mapping pipeline evaluated against the current `41bbfca` Phase 2 bundle (`models/visionEvalMetrics.json`): Set A exact 11v11 share `0.3243` (37 plays), mean field mapping error `2.877` yds (p90 `6.312` yds), and `11` offense / `11` defense on the real broadcast practice frame. Synthetic player fill colors match the UI legend (`#467db9` Offense, `#be5a55` Defense), and `fieldMap.py` reports empirical Set A error bands instead of hardcoded estimates.
- **Phase 4 App and Packaging (`src/predictorPipeline.py`, `app/server.py`, `web/`, `Dockerfile`, `run_app.sh`)**: FastAPI backend with dependency-free HTML/CSS/JS frontend, 4-point manual field calibration, interactive pre-play diagram, empirical evidence panel, and selection-bias disclaimer. `Dockerfile` uses `python:3.13-slim` (matching `.venv` Python `3.13.9`), and retired `streamlit` has been removed from `requirements.txt` (old UI preserved in `legacy/app.py`).
- **Tests (`tests/`)**: All 24 pytest tests pass across data loaders, feature builders, homography math, samples invariants, pipeline stages, FastAPI endpoints, and end-to-end prediction.

## What Is Stubbed or Blocked

- **Real Broadcast Video Datasets (Set B)**: Kaggle competitions (`nfl-health-and-safety-helmet-assignment` and `nfl-impact-detection`) return HTTP 403 Forbidden until competition rules are accepted on Kaggle.com (logged in `BLOCKERS.md`). Video tracking (`src/pipeline/track.py`) remains stubbed.
- **nflverse Participation Table**: `nfl_data_py` v0.3.2 has no `import_participation_data` attribute, so `nflversePlays.parquet` contains the 26 core play-by-play columns.
- **GitHub CLI (`gh`)**: Not installed locally; commits are pushed directly to `origin main` via `git push`.

## Exact Commands to Run the App

```powershell
.\.venv\Scripts\uvicorn.exe app.server:app --host 0.0.0.0 --port 8000
```

Or via Docker:

```bash
docker build -t nfl-defensive-predictor .
docker run -p 8000:8000 nfl-defensive-predictor
```

## Top 5 Next Steps

1. Collect and label 50 to 100 real All-22 and broadcast pre-snap screenshots to test and calibrate player detection and homography line detection across camera angles.
2. Accept Set B Kaggle rules to fine-tune the detector on real NFL broadcast footage and evaluate 10 Hz video tracking.
3. Quantify manual 4-point calibration mapping error on held-out broadcast frames rather than leaving it unmeasured.
4. Incorporate propensity-score weighting or doubly robust estimation in Model C to reduce play-calling selection bias in EPA rankings.
5. Expand nflverse integration using direct Parquet downloads from nflverse-data releases for 2023 to 2024 participation and defensive personnel fields.
