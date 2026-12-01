# Progress

- Phase 0 complete: downloaded Kaggle BDB 2025 (136 games, 16,124 plays, 9 tracking weeks) and nflverse 2022-2024 (148,591 plays), verified schemas, built `data/processed/snapPositions.parquet` (370,852 rows), and passed `tests/test_data.py`.
- Phase 1 complete: trained LightGBM models A (run/pass), B (man/zone, coverage, blitz), and C (expected EPA) with game-level splits and shrinkage; 6/6 tests pass.
- Phase 2 complete: trained position-based LightGBM models (shell, man/zone, coverage, blitz, run box, run front) with and without noise/dropout augmentation; 10/10 Phase 0-2 tests pass.
- Phase 3 complete: implemented YOLO + jersey-clustering + Hough yard-line homography vision pipeline, synthetic field renderer, and debug overlays; 13/13 tests pass.
- Phase 4 complete: integrated end-to-end predictor pipeline, Streamlit app with bias disclaimer, requirements.txt, run_app.sh, and Dockerfile; 14/14 tests pass and streamlit smoke test verified.
- Phase 5 complete: wrote README.md, RESULTS.md (with 3 measured resume bullets), and SUMMARY.md; verified clean repo scan and pushed to main.
