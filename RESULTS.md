# Results

All metrics are reported on held-out test games (15% of 136 games from the 2022 NFL season, weeks 1 to 9), split by `gameId` with zero game overlap between train, validation, and test sets.

## Phase 1: Tabular Situation Models (LightGBM)

Includes quarter, half-clock, two-minute warning, end-of-half/game, and clock-pressure features (`595ed2f`), matching `models/phase1Metrics.json`.

| Model | Target | Test Accuracy | Baseline Acc | Test LogLoss | Baseline LogLoss | ECE | N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | Run vs Pass | 0.7674 | 0.6058 | 0.4770 | 0.6706 | 0.0081 | 2532 |
| Model B | Man / Zone / Other (Dropbacks) | 0.7386 | 0.6975 | 0.5812 | 0.7413 | 0.0205 | 1534 |
| Model B | Coverage (7-class, Dropbacks) | 0.3853 | 0.3292 | 1.5283 | 1.7326 | 0.0487 | 1534 |
| Model B | Blitz (5+ rushers, Dropbacks) | 0.7269 | 0.7269 | 0.5458 | 0.5864 | 0.0211 | 1534 |

Model C (Expected EPA Regressor, N = 2532):
- Test RMSE: 1.3689 (mean baseline RMSE: 1.3793)
- Test MAE: 0.9583 (mean baseline MAE: 0.9685)

## Phase 2: Position-Based Defense Models (Clean vs Noisy/Dropout Test)

Trained with Gaussian position noise (`std = 1.4` yds), far-field dropout (`p = 0.20` beyond 16 yds), and LOS-area occlusion dropout (`p = 0.25`) (`78dd6b7`), matching `models/phase2Metrics.json`.

| Target | Variant | Clean Test Acc | Noisy Test Acc | Baseline Acc | Clean LogLoss | Noisy LogLoss | Baseline LogLoss | N |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Shell (3-class) | No Aug | 0.7125 | 0.5926 | 0.5391 | 0.6087 | 0.8372 | 0.9100 | 1534 |
| Shell (3-class) | With Aug | 0.7093 | 0.6369 | 0.5391 | 0.6028 | 0.7384 | 0.9100 | 1534 |
| Man / Zone (3-class) | No Aug | 0.8018 | 0.7034 | 0.6975 | 0.4793 | 0.7013 | 0.7413 | 1534 |
| Man / Zone (3-class) | With Aug | 0.8005 | 0.7425 | 0.6975 | 0.4817 | 0.6125 | 0.7413 | 1534 |
| Coverage (7-class) | No Aug | 0.5111 | 0.3794 | 0.3292 | 1.2663 | 1.5968 | 1.7326 | 1534 |
| Coverage (7-class) | With Aug | 0.5078 | 0.4107 | 0.3292 | 1.2619 | 1.5020 | 1.7326 | 1534 |
| Blitz (2-class) | No Aug | 0.7744 | 0.7164 | 0.7269 | 0.4674 | 0.5570 | 0.5864 | 1534 |
| Blitz (2-class) | With Aug | 0.7699 | 0.7353 | 0.7269 | 0.4764 | 0.5319 | 0.5864 | 1534 |
| Run Box (3-class) | No Aug | 1.0000 | 0.6062 | 0.5862 | 0.0000 | 6.1498 | 0.9470 | 998 |
| Run Box (3-class) | With Aug | 0.9990 | 0.6563 | 0.5862 | 0.0335 | 0.7910 | 0.9470 | 998 |
| Run Front (3-class) | No Aug | 1.0000 | 0.3096 | 0.5691 | 0.0001 | 9.2983 | 0.9813 | 998 |
| Run Front (3-class) | With Aug | 0.9990 | 0.6152 | 0.5691 | 0.0583 | 0.8765 | 0.9813 | 998 |

## Phase 3: Vision Pipeline

Re-evaluated against the current `78dd6b7` `models/phase2Bundle.joblib` and latest `src/pipeline/detect.py` / `src/pipeline/fieldMap.py`, matching `models/visionEvalMetrics.json`.

### Set A (Rendered Held-Out Games, 200 Test Images)
- Detection (`models/setA_detector.pt`, 2-class `offense` / `defense`):
  - Precision: `0.9399`
  - Recall: `0.9277`
  - mAP@0.5: `0.9624`
  - mAP@0.5:0.95: `0.6902`
- Exact 11 offense and 11 defense share (37 evaluated plays): `0.3243` (12 of 37 plays; superseded pre-`78dd6b7` baseline was `0.0526` across 38 plays).
- Field mapping error (37 evaluated plays):
  - Mean error: `2.877` yards (superseded pre-`78dd6b7` baseline: `8.525` yards)
  - 90th percentile error: `6.312` yards (superseded pre-`78dd6b7` baseline: `19.471` yards)

### Downstream Phase 2 Impact (22 Held-Out Dropbacks, Vision-Mapped vs True Tracking Positions)
- Shell accuracy: `0.5909` (vision-mapped) vs `0.6818` (true tracking positions)
- Man/Zone accuracy: `0.5909` (vision-mapped) vs `0.6364` (true tracking positions)
- Blitz accuracy: `0.5000` (vision-mapped) vs `0.6364` (true tracking positions)

### Real Data (Set B and Practice Broadcast Frame)
- Kaggle Set B competitions (`nfl-health-and-safety-helmet-assignment` and `nfl-impact-detection`) returned HTTP 403 Forbidden (rules not accepted), so real-footage fine-tuning and 10 Hz video tracking evaluation are blocked.
- Practice real broadcast image (`docs/samples_real/real_broadcast_practice.jpg`): detected `11` offense and `11` defense (`exact11v11 = True`, improved from `8` offense / `9` defense in the superseded pre-`78dd6b7` evaluation).

## Resume Bullets

- Built an end-to-end NFL pre-snap prediction pipeline on 16,124 plays (136 games) from Big Data Bowl 2025, improving run/pass accuracy to 76.74% (0.4770 log loss vs 0.6706 baseline, 0.0081 ECE) using LightGBM with game-level splits, clock-pressure features, and empirical Bayes team shrinkage.
- Engineered canonical pre-snap player-geometry features from 370,852 tracking rows, boosting dropback man/zone accuracy from 73.86% to 80.05% and 7-class coverage accuracy from 38.53% to 50.78% over situation-only baselines.
- Trained position-augmented defensive models with Gaussian coordinate noise, far-field dropout, and LOS-occlusion dropout, cutting noisy-test log loss on run front classification from 9.2983 to 0.8765 and serving predictions in a Dockerized FastAPI web app.
