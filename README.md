# NFL Pre-Snap Defensive Predictor

Pre-snap NFL defensive predictor combining YOLOv8 player detection and homography field mapping with LightGBM coverage, blitz, and run/pass models served via FastAPI.

> **Live Recorded Visualizer:** [https://dhruvkithany.github.io/NFLDefensivePredictor/](https://dhruvkithany.github.io/NFLDefensivePredictor/) — static recorded visualizer live on GitHub Pages (no live backend; local Docker/FastAPI for custom uploads).
>
> **Status: recorded Film Room visualizer and research prototype (Part 17 Set B Track H pilot benchmark complete, benchmark-only / no-ship).** Not a live production backend; active development is paused at a defensible snapshot with distinct evaluation regimes:
> tabular models evaluated on held-out Big Data Bowl 2025 games, and a vision front end evaluated
> separately on rendered synthetic Set A frames plus 3 real FOX NFL broadcast spot-check frames.
> End-to-end accuracy drops when vision-mapped coordinates replace true tracking; both numbers are reported below.

## Screenshot

Dark mode (`1440×900` composite — Detection overlay with aligned Offense/Defense colors, Run/Pass split and rationale bullets, Defensive Look coverage probabilities with majority base rates, observational Ranked Plays expected EPA table, Pre-Play Diagram, and Evidence with empirical Set A error bands):

![Dark mode UI composite showing Detection, Run or pass, Defensive look coverage probabilities with base rates, observational Ranked plays expected EPA, Pre-play diagram, and Evidence](docs/screenshots/dark_1440.png)

Mobile capture: [docs/screenshots/light_390.png](docs/screenshots/light_390.png)

## What It Does

1. **Image in (`src/pipeline/ingest.py`)**: Decodes a pre-snap field image (minimum `160×120`).
2. **Player detection (`src/pipeline/detect.py`)**: Reads detector paths from `config.yaml` (`phase3.setADetectorModel` and `phase3.detectorModel`). Uses two distinct detector paths: `models/gridiron_yolov8.pt` for real FOX broadcast frames and `models/setA_detector.pt` (2-class YOLOv8n with `2×2` tiled recovery) for rendered synthetic Set A frames, falling back to an HSV color-contour detector on synthetic renders when YOLO weights are unavailable.
3. **Homography & field mapping (`src/pipeline/fieldMap.py`)**: Projects player feet into ball-centered canonical coordinates via `hough-lines` for real FOX broadcast frames (or manual 4-point calibration), with `FieldKeypointNet` CNN fallback when fewer than 4 Hough yard lines are detected; clusters teams in Lab color space and caps each side to 11 players.
4. **Spatial feature extraction (`src/phase2Features.py`, `src/pipeline/formation.py`)**: Extracts 50 ball-centered pre-snap geometry features (OL/DL groups, canonical sorted skill/LB/DB slots, box/depth/width stats). Scorebug reading via `EasyOCR` is optional (`yardline100` defaults explicitly to `45` when not present in OCR).
5. **Defensive look prediction (`src/pipeline/defense.py`)**: Runs six Phase 2 LightGBM classifiers (Shell, Man/Zone, 7-class Coverage, Blitz, Run Box, Run Front) trained with Gaussian position noise (`std = 1.4` yds), far-field dropout (`p = 0.20` beyond 16 yds), and LOS occlusion dropout (`p = 0.25`).
6. **Run/pass & play ranking (`src/pipeline/recommend.py`)**: Runs Phase 1 LightGBM Model A (Run vs Pass, with quarter/half-clock/two-minute warning features and empirical Bayes team shrinkage `m = 30.0`) and marginalizes Model C expected EPA over defensive look probabilities to return the top `topKPlays` (`5`) offensive play types with uncertainty.
7. **Rationale & UI (`src/pipeline/explain.py`, `app/server.py`, `web/`)**: Generates 4 template-driven rationale bullets and serves an interactive Canvas pre-play diagram and 4-point calibration UI via FastAPI.

## Results

| Task | Situation only (Phase 1) | + Spatial features (Phase 2) | Majority base |
| --- | ---: | ---: | ---: |
| Man / Zone (3-class) | 73.86% | **80.05%** | 69.75% |
| Coverage (7-class) | 38.53% | **50.78%** | 32.92% |
| Blitz | 72.69% | **76.99%** | 72.69% |
| Defensive Shell (3-class) | Not modeled | **70.93%** | 53.91% |
| Run vs Pass | **76.74%** | Not modeled | 60.58% |

Held-out test: 21 games, 2,532 plays (1,534 dropbacks, 998 runs), `gameId` split, seed 42.
- Phase 1 Run/Pass: `0.4770` vs `0.6706` base LogLoss, `0.0081` ECE.
- Phase 2 clean LogLoss: Man/Zone `0.4817`, Coverage `1.2619`, Blitz `0.4764`, Shell `0.6028`.
Noise/dropout augmentation cut noisy-test LogLoss on Run Front from `9.2983` to `0.8765` and Run Box from `6.1498` to `0.7910` (at `<0.5 pp` clean dropback accuracy cost).

**Phase 3 vision-mapped end to end (22 dropbacks):**

| Task | True tracking | Vision-mapped | Drop |
| --- | ---: | ---: | ---: |
| Shell (3-class) | 68.18% | 59.09% | -9.09 pp |
| Man / Zone (3-class) | 63.64% | 59.09% | -4.55 pp |
| Blitz | 63.64% | 50.00% | -13.64 pp |

Detector mAP@0.5 `0.9624` on **rendered synthetic Set A** frames (200 test images; `0.6902` mAP@0.5:0.95, precision `0.9399`, recall `0.9277`), not real broadcast footage. End-to-end Set A exact 11v11 count share is `12/37` (`32.43%`), with homography mean error `2.877 yd` (`6.312 yd` p90). **Vision pilot 13/22 (59.09%, Wilson CI 39–77%)** reports **vision-mapped pilot accuracy** for Shell and Man/Zone (not a "vision gap"). Coverage (7-class) is **not yet evaluated downstream on vision-mapped plays**.

The 8 synthetic plays shown in the live recorded visualizer are **recorded stress examples** (incomplete detected counts `5v10`–`11v8`), **not** clean held-out proof.

On 3 real FOX NFL broadcast frames from **Tennessee Titans at Las Vegas Raiders (Sunday, December 27, 2026, Allegiant Stadium; Final: LV 16, TEN 10)**, `gridiron_yolov8.pt` fallback + `hough-lines` detects `11` offense and `11` defense on all 3 (unretouched outputs; some jersey-clustering swaps remain):

- `ten_lv_3rd_and_6.jpg` — Q2 8:58, TEN ball, 3rd & 6 at **LV 46** (TEN 0, LV 10): Cam Ward sacked by Adam Butler for -7 yds (`4th & 13 at TEN 47`). Coverage/blitz not publicly charted.
- `ten_lv_3rd_and_1.jpg` — Q1 12:46, LV ball, 3rd & 1 at **TEN 39** (TEN 0, LV 0): Ashton Jeanty rush up the middle for 12 yds (`1st & 10 at TEN 27`). Run play; front not charted.
- `ten_lv_1st_and_10.jpg` — Q1 12:09, LV ball, 1st & 10 at **TEN 27** (TEN 0, LV 0): Ashton Jeanty wildcat direct snap right end for -2 yds (`2nd & 12 at TEN 29`). Run play; front not charted.

All numbers trace directly to tracked JSON artifacts in `models/` (`phase1Metrics.json`, `phase2Metrics.json`, `setA_detector_metrics.json`, `visionEvalMetrics.json`). See [RESULTS.md](RESULTS.md) for the complete tables.

## Run it

Docker:

```bash
docker build -t nfl-defensive-predictor .
docker run --rm -p 8000:8000 nfl-defensive-predictor
# open http://localhost:8000
```

Local:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows; use source .venv/bin/activate elsewhere
pip install -r requirements.txt
uvicorn app.server:app --host 0.0.0.0 --port 8000
```

Tests & visualizer release verification:

```bash
python -m pytest -q                              # 150 passed across 23 pytest modules
node --test tests/js/state.test.mjs              # 26/26 visualizer state & hash tests
node --test tests/js/diagramGeometry.test.mjs    # 8/8 diagram geometry tests
python -m src.exportStaticVisualizer             # regenerate docs/visualizer/data.json
python scripts/build_visualizer_release.py       # stamp release meta/asset versions & release.json
python scripts/build_visualizer_release.py --check  # fail-closed validation (used in CI)
```

> **GitHub Pages caching note:** Static assets (`style.css`, `state.js`, `diagram.js`, `app.js`, and `data.json`) are cache-busted with release/SHA query parameters generated by `scripts/build_visualizer_release.py`. GitHub Pages still serves `index.html` with its default HTTP cache headers, so returning visitors may briefly see a cached HTML document until the browser revalidates.

### Model weights & fresh-clone note

- **Included in repo:** `models/phase1Bundle.joblib` (`3.00 MiB`) and `models/phase2Bundle.joblib` (`16.14 MiB`) are intentionally tracked so tabular inference, the FastAPI UI on synthetic samples (via color-contour fallback), and all 150 passed across 23 pytest modules run from a fresh clone.
- **Not included in repo (`*.pt` is gitignored):**
  - `models/setA_detector.pt` (`6.16 MiB`) — retrain locally with `python -m src.renderSetA` followed by `python -m src.trainSetADetector` (requires Big Data Bowl 2025 data).
  - `models/fieldKeypoints.pt` (`1.02 MiB`) — retrain locally with `python -m src.trainKeypointModel` (requires rendered Set A keypoints).
  - `models/gridiron_yolov8.pt` (`49.63 MiB`) — download from Hugging Face [`lmarte17/gridiron-ai-football-detector`](https://huggingface.co/lmarte17/gridiron-ai-football-detector) (MIT license) and place at `models/gridiron_yolov8.pt`.
  - `yolov8n.pt` (`6.25 MiB`) — automatically downloaded by `ultralytics` when initializing training.
- Without the `.pt` weights, the pipeline automatically falls back to HSV yard-line homography and the color-contour player detector for synthetic top-down renders; real broadcast frame detection requires `gridiron_yolov8.pt`.

## Data

Training data is NFL Big Data Bowl 2025 tracking data (136 games, 16,124 raw plays),
obtained from Kaggle (`https://www.kaggle.com/datasets/ameau01/nfl-big-data-bowl-2025-archived-data`). Raw and processed data are gitignored and are **not** redistributed
in this repo. 15,959 non-kneel plays are modeled (165 QB kneels dropped; 370,852 snap-frame tracking rows). Splits are grouped by `gameId`
(95 / 20 / 21 games, seed 42) so no game appears in two splits.

`nflverse` play-by-play data (2022–2024, 148,591 rows) is downloaded by `src/dataDownload.py` for reference only and is **unused in model training**.

## Limitations

- **Synthetic detector domain gap:** `0.9624` mAP@0.5 is measured on **rendered synthetic Set A** frames, not real broadcast TV footage. Three real FOX NFL broadcast frames (**TEN @ LV, Sunday, December 27, 2026, Allegiant Stadium; Final: LV 16, TEN 10**) have been spot-checked (`11` offense / `11` defense via `gridiron_yolov8.pt` fallback + `hough-lines`, unretouched outputs with some jersey-clustering swaps remaining):
  - `ten_lv_3rd_and_6.jpg`: Q2 8:58, TEN ball, 3rd & 6 at **LV 46** (TEN 0, LV 10), Cam Ward sacked by Adam Butler for -7 yds (`4th & 13 at TEN 47`). Coverage/blitz not publicly charted.
  - `ten_lv_3rd_and_1.jpg`: Q1 12:46, LV ball, 3rd & 1 at **TEN 39** (TEN 0, LV 0), Ashton Jeanty rush up the middle for 12 yds (`1st & 10 at TEN 27`). Run play; front not charted.
  - `ten_lv_1st_and_10.jpg`: Q1 12:09, LV ball, 1st & 10 at **TEN 27** (TEN 0, LV 0), Ashton Jeanty wildcat direct snap right end for -2 yds (`2nd & 12 at TEN 29`). Run play; front not charted.
- **Vision evaluation scope:** Downstream vision-mapped evaluation covers 22 dropbacks only (**Vision pilot 13/22 (59.09%, Wilson CI 39–77%)** vision-mapped pilot accuracy for Shell and Man/Zone; Blitz `50.00%`). Coverage (7-class) is not yet evaluated downstream on vision-mapped plays. The 8 synthetic plays in the live recorded visualizer are **recorded stress examples** (incomplete counts `5v10`–`11v8`), not clean held-out proof.
- **Set B Track H pilot benchmark (unblocked 2027-01-02; no-ship):** Kaggle competitions `nfl-health-and-safety-helmet-assignment` and `nfl-impact-detection` were unblocked on 2027-01-02 under **Competition-Use Only / no redistribution** terms (raw files and weights stay local and gitignored; see [docs/DATA_RIGHTS_SET_B.md](docs/DATA_RIGHTS_SET_B.md) and [docs/SET_B_DATA_CARD.md](docs/SET_B_DATA_CARD.md)). Both share byte-identical `image_labels.csv` (helmet boxes only, NOT full-body player boxes or coverage labels). On a play-grouped, leakage-checked locked `test_gold` pilot (`100` imgs, `1,976` helmet boxes, `83` groups; seed `20270102`, touched once per arm), synthetic `setA_detector.pt` flooded real frames (`8,654` preds, `66.78` count MAE), incumbent `gridiron_yolov8.pt` beat COCO `yolov8n` (`83.76%` vs `70.34%` center-inside-body-box rate; `177` refs excluded), and a CPU-limited 8-epoch 1-class YOLOv8n helmet detector reached `P 0.7260`, `R 0.5982`, `mAP@0.5 0.5501`, `mAP@0.5:0.95 0.2285` (`4.46` FP/img, `exact22_helmets 3.03%`, **benchmark-only / no-ship**; weights local only). Real-broadcast downstream coverage accuracy remains unmeasurable; the `13/22` pilot stands unchanged. See [docs/SETB_DETECTOR.md](docs/SETB_DETECTOR.md) and [docs/SETB_DOWNSTREAM.md](docs/SETB_DOWNSTREAM.md).
- **Tautological clean Run Box / Run Front scores:** Clean accuracy near 100% is expected because those labels are deterministic functions of input features (`boxCount`, `dlCount`). Only the noisy-test robustness metrics (`Run Front` LogLoss `9.2983 → 0.8765`, `Run Box` `6.1498 → 0.7910`) are meaningful.
- **Observational EPA rankings:** Model C (`RMSE 1.3689` vs `1.3793` mean baseline) fits observational play-calling data without propensity weighting, so rankings reflect historical coach tendencies rather than causal treatment effects.
- **Scorebug OCR limitations:** The default placeholder `yardline = 45` (`yardline100: 45`, `yardlineExtracted: false`) only applies when scorebug/yardline is not extracted; the 3 real FOX frames use verified `LV 46`, `TEN 39`, and `TEN 27`. Static images cannot observe pre-snap motion or shifts.
- **Preserved failure cases (`docs/failures/`):**
  - `setA_count_mismatch_1.png`, `setA_count_mismatch_2.png`, `setA_count_mismatch_3.png`: Rendered Set A frames where homography/recovery produced non-11v11 counts (crowded linemen overlap, edge crops, or yard-line/hash artifacts).
  - `setA_fail_1.png`, `setA_fail_3.png`: Oblique/end-zone rendered Set A plays with fewer than 10 players detected or homography failure.
  - `real_broadcast_count_mismatch.png`: Earlier pre-`78dd6b7` CBS broadcast overlay (`8` offense / `9` defense before the tuned recovery update; current pipeline detects `11` / `11` on that single frame).

## Repo Map

```text
app/               FastAPI server (server.py)
web/               Zero-dependency HTML/CSS/JS Canvas UI
src/               Training, ETL, evaluation, and synthetic sample scripts
src/pipeline/      Modular inference stages (ingest, detect, fieldMap, formation, defense, recommend, explain)
src/               Part 4 standalone experimental utilities (not yet wired into live FastAPI/exporter pipeline; unit-tested):
                   src/pipeline/disguiseMotion.py, src/pipeline/roleConstraints.py, src/syntheticManifest.py, src/uncertaintyTools.py
models/            Tracked LightGBM bundles (phase1/phase2) + metric JSONs (*.pt weights gitignored)
samples/           8 synthetic test-play PNG/JSON pairs (visualizer uses them as recorded stress examples, incomplete counts 5v10–11v8; overlays/ gitignored)
tests/             150 passed across 23 pytest modules + 34 Node tests (state 26, diagram 8)
docs/              Cropped UI screenshots, failure overlays (docs/failures/), and design notes
docs/visualizer/   Static recorded visualizer assets (state.js, diagram.js, app.js, style.css, data.json, release.json)
scripts/           Release stamping & fail-closed validation (build_visualizer_release.py)
```

> **Release metadata:** Visualizer release identity, schema version (`2`), asset hash, and data SHA-256 are stamped into `docs/index.html` meta tags and `docs/visualizer/release.json` by `python scripts/build_visualizer_release.py` and verified in CI with `--check`.

## Docs

- [RESULTS.md](RESULTS.md) — Full Phase 1, Phase 2, and Phase 3 test-set tables
- [DATASETS.md](DATASETS.md) — Data sources, terms, and model/library licenses
- [docs/VISION_NOTES.md](docs/VISION_NOTES.md) — Set A detector, `FieldKeypointNet`, and pipeline notes
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md) — Model provenance, sizes, licenses, and synthetic Set A limitations
- [docs/samples_real/rights.csv](docs/samples_real/rights.csv) — Real broadcast frame provenance and permission tracker
- [docs/UI_NOTES.md](docs/UI_NOTES.md) — FastAPI + Canvas frontend notes
- [docs/DECISIONS.md](docs/DECISIONS.md) — Architectural decision log
- [docs/EPA_AND_MODELING_PLAN.md](docs/EPA_AND_MODELING_PLAN.md) — Roadmap for propensity-weighted/causal EPA modeling and evaluation
- [docs/DETECTION_BENCHMARK_PROTOCOL.md](docs/DETECTION_BENCHMARK_PROTOCOL.md) — Real-broadcast detection and homography benchmark protocol
- [docs/DATA_RIGHTS_SET_B.md](docs/DATA_RIGHTS_SET_B.md) - Kaggle Set B rights ledger and containment rules
- [docs/SET_B_DATA_CARD.md](docs/SET_B_DATA_CARD.md) - Aggregate-only Set B Track H pilot data card
- [docs/SETB_DETECTOR.md](docs/SETB_DETECTOR.md) - Locked Set B Track H baseline and CPU fine-tune report
- [docs/SETB_DOWNSTREAM.md](docs/SETB_DOWNSTREAM.md) - Set B downstream Layer A-D status and 13/22 pilot decision
- [docs/COVERAGE_LABEL_ONTOLOGY.md](docs/COVERAGE_LABEL_ONTOLOGY.md) - Pinned Phase 2 bundle label orders and ontology

## Licenses and Credits

No repository license has been granted yet. Public visibility does not grant reuse rights.

- **Ultralytics YOLOv8:** AGPL-3.0 open-source license. (Before adopting YOLO components in commercial/closed-source software, review AGPL-3.0 obligations. Repository `LICENSE` decision is still pending: AGPL-3.0 vs detector swap.)
- **`gridiron_yolov8.pt`:** [`lmarte17/gridiron-ai-football-detector`](https://huggingface.co/lmarte17/gridiron-ai-football-detector) (MIT license weights, trained on `boilermake-2025/presnaps-large-model`, CC BY 4.0).
- **NFL Big Data Bowl 2025:** Kaggle competition archive for educational and non-commercial research use; raw/processed tracking data is not redistributed here.
- **EasyOCR:** Apache-2.0 license, used for optional broadcast scorebug OCR.

Not affiliated with the NFL.
