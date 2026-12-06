# Decisions

1. GitHub setup: `gh` CLI is not installed on this machine. The private repository was already created at `https://github.com/DhruvKithany/NFLDefensivePredictor` and linked as `origin` on branch `main`. Commits will be pushed directly using `git push`.
2. Virtual environment: Created a local Python 3.13 virtual environment at `.venv/` to isolate dependencies without polluting global Python.
3. Kaggle token storage: Configured `KAGGLE_API_TOKEN` in the runtime environment and `~/.kaggle/access_token` outside the repo so no credentials exist inside the workspace.
4. nflverse participation data: `nfl_data_py` v0.3.2 does not expose `import_participation_data`; `nflversePlays.parquet` stores the 26 core play-by-play situation columns across 2022-2024 (148,591 plays).
5. Phase 1 label grouping: Grouped `pff_passCoverage` into 7 classes (`Cover-0`, `Cover-1`, `Cover-2`, `Cover-3`, `Cover-6`, `Quarters`, `Other`), defined `isBlitz` as `numPassRushers >= 5` from `wasInitialPassRusher`, and defined 5 offensive play types (`Inside Run`, `Outside Run`, `Short Pass`, `Deep Pass`, `Play Action Pass`).
6. UI redesign: Replaced Streamlit sidebar and card layout with a single-column `1100px` max-width hairline layout in `assets/style.css` and `ui/components.py`. Added an optional `quietStyle=False` parameter to `drawDebugOverlay` and `runVisionPipeline` so the UI renders muted blue/red boxes without altering any vision or model logic.
7. Custom FastAPI + static frontend: Replaced the Streamlit UI with a FastAPI backend (`app/server.py`) and a dependency-free HTML/CSS/JS frontend (`web/index.html`, `web/style.css`, `web/app.js`), moving the old Streamlit app to `legacy/app.py`. Kept all model, vision, and data modules unchanged.
