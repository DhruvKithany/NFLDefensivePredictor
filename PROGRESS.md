# Progress

> **Snapshot note (2026-12-31):** Milestone log superseded by [RESULTS.md](RESULTS.md) and the on-disk JSONs in `models/`.

- Phase 0 complete: downloaded Kaggle BDB 2025 (136 games, 16,124 plays, 9 tracking weeks) and nflverse 2022-2024 (148,591 plays), verified schemas, built `data/processed/snapPositions.parquet` (370,852 rows), and passed `tests/test_data.py`.
- Phase 1 complete: trained LightGBM models A (run/pass), B (man/zone, coverage, blitz), and C (expected EPA) with game-level splits, empirical Bayes shrinkage, and clock-pressure features (`bdbc461`: Run/Pass 76.74%, LL 0.4770, ECE 0.0081; EPA RMSE 1.3689).
- Phase 2 complete: trained position-based LightGBM models (shell, man/zone, coverage, blitz, run box, run front) with Gaussian noise, far-field dropout, and LOS-occlusion augmentation (`41bbfca`: Man/Zone 80.05%, Coverage 50.78%, Blitz 76.99%, Shell 70.93%, Run Front noisy LL 9.2983 -> 0.8765).
- Phase 3 complete: modularized vision pipeline (`src/pipeline/`), trained Set A detector and keypoint model, aligned synthetic player colors (`#467db9` Offense, `#be5a55` Defense), replaced hardcoded `mappingErrEstYards` with empirical Set A error bands, and re-evaluated `models/visionEvalMetrics.json` against the `41bbfca` bundle (Set A mean 2.877 yds, p90 6.312 yds, exact 11v11 0.3243; real broadcast practice frame 11v11).
- Phase 4 complete: replaced retired Streamlit UI (archived in `legacy/app.py`) with FastAPI (`app/server.py`) + custom HTML/CSS/JS frontend (`web/`), removed unused `streamlit` from `requirements.txt`, aligned `Dockerfile` to `python:3.13-slim`, and verified 24/24 pytest tests pass.
- Phase 5 complete: reconciled `README.md`, `RESULTS.md`, `SUMMARY.md`, `PROGRESS.md`, and `VISION_NOTES.md` with on-disk metrics, recaptured full-page screenshots showing Defensive look coverage probabilities and Ranked plays EPA rankings, and cleaned up working-tree artifacts.
