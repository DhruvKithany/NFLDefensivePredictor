# Results

All metrics are reported on held-out test games (15% of 136 games from the 2022 NFL season, weeks 1 to 9), split by `gameId` with zero game overlap between train, validation, and test sets.

## Phase 1: Tabular Situation Models (LightGBM)

| Model | Target | Test Accuracy | Baseline Acc | Test LogLoss | Baseline LogLoss | ECE | N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Model A | Run vs Pass | 0.7705 | 0.6058 | 0.4809 | 0.6706 | 0.0146 | 2532 |
| Model B | Man / Zone / Other (Dropbacks) | 0.7379 | 0.6975 | 0.5778 | 0.7413 | 0.0206 | 1534 |
| Model B | Coverage (7-class, Dropbacks) | 0.3918 | 0.3292 | 1.5276 | 1.7326 | 0.0450 | 1534 |
| Model B | Blitz (5+ rushers, Dropbacks) | 0.7249 | 0.7269 | 0.5497 | 0.5864 | 0.0197 | 1534 |

Model C (Expected EPA Regressor, N = 2532):
- Test RMSE: 1.3701 (mean baseline RMSE: 1.3793)
- Test MAE: 0.9564 (mean baseline MAE: 0.9685)

## Phase 2: Position-Based Defense Models (Clean vs Noisy/Dropout Test)

| Target | Variant | Clean Test Acc | Noisy Test Acc | Baseline Acc | Clean LogLoss | Noisy LogLoss | Baseline LogLoss | N |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Shell (3-class) | No Aug | 0.7125 | 0.6825 | 0.5391 | 0.6087 | 0.6673 | 0.9100 | 1534 |
| Shell (3-class) | With Aug | 0.7210 | 0.6936 | 0.5391 | 0.6059 | 0.6398 | 0.9100 | 1534 |
| Man / Zone (3-class) | No Aug | 0.8018 | 0.7666 | 0.6975 | 0.4793 | 0.5544 | 0.7413 | 1534 |
| Man / Zone (3-class) | With Aug | 0.8090 | 0.7784 | 0.6975 | 0.4708 | 0.5205 | 0.7413 | 1534 |
| Coverage (7-class) | No Aug | 0.5111 | 0.4687 | 0.3292 | 1.2663 | 1.3579 | 1.7326 | 1534 |
| Coverage (7-class) | With Aug | 0.5169 | 0.4870 | 0.3292 | 1.2525 | 1.3313 | 1.7326 | 1534 |
| Blitz (2-class) | No Aug | 0.7744 | 0.7425 | 0.7269 | 0.4674 | 0.5103 | 0.5864 | 1534 |
| Blitz (2-class) | With Aug | 0.7777 | 0.7647 | 0.7269 | 0.4630 | 0.4885 | 0.5864 | 1534 |
| Run Box (3-class) | No Aug | 1.0000 | 0.8016 | 0.5862 | 0.0000 | 3.0054 | 0.9470 | 998 |
| Run Box (3-class) | With Aug | 0.9870 | 0.7966 | 0.5862 | 0.1076 | 0.5621 | 0.9470 | 998 |
| Run Front (3-class) | No Aug | 1.0000 | 0.6733 | 0.5691 | 0.0001 | 4.8561 | 0.9813 | 998 |
| Run Front (3-class) | With Aug | 0.9880 | 0.6924 | 0.5691 | 0.1379 | 0.7075 | 0.9813 | 998 |

## Phase 3: Vision Pipeline

- Real broadcast frames are untested (no real broadcast images were provided in `samples/`).
- Tested on 5 synthetic field renders generated from `snapPositions.parquet`: 5/5 succeeded, averaging 15.8 detected players and 9.0 detected yard lines.
- Blank/uncalibrated failure case cleanly rejected (`Too few yard lines detected (0 < 4)`).

## Resume Bullets

- Built an end-to-end NFL pre-snap prediction pipeline on 16,124 plays (136 games) from Big Data Bowl 2025, improving run/pass accuracy to 77.05% (0.4809 log loss vs 0.6706 baseline) using LightGBM with game-level splits and empirical Bayes team shrinkage.
- Engineered canonical pre-snap player-geometry features from 370,852 tracking rows, boosting dropback man/zone accuracy from 73.79% to 80.90% and 7-class coverage accuracy from 39.18% to 51.69% over situation-only baselines.
- Trained position-augmented defensive models with Gaussian coordinate noise and far-field dropout, cutting noisy-test log loss on run front classification from 4.8561 to 0.7075 and serving predictions in a Dockerized Streamlit app.
