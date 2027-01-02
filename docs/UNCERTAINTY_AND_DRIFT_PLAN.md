# Uncertainty, Calibration, Conformal & Drift Plan

This document specifies the Part 4 uncertainty, calibration, conformal prediction, human-audit, drift monitoring, and grouped-evaluation protocol for `DefensivePredictor`. Utilities are implemented in [`src/uncertaintyTools.py`](../src/uncertaintyTools.py) and tested in [`tests/test_uncertainty_tools.py`](../tests/test_uncertainty_tools.py).

## 1. Current Repo Baseline (Measured Here)

| Stage | Metric | Value | Notes |
| --- | --- | --- | --- |
| Phase 1 (Run/Pass) | ECE | `0.0081` | Measured in this repo |
| Phase 2 (Man/Zone) | ECE | `0.0100` | Measured in this repo |
| Phase 2 (Coverage) | Log-loss | `1.2619` | Measured in this repo |
| Vision Pilot | Accuracy / Wilson 95% CI | `13/22` (`39–77%`) | Measured in this repo; small sample size drives wide CI |

> All other benchmark numbers referenced below are explicitly tagged as **external literature reference — NOT measured in this repo**.

## 2. Layered Uncertainty Taxonomy

1. **Aleatoric disguise**: Pre-snap defensive shells are intentionally ambiguous; irreducible overlap between Cover 2/4/6 or simulated pressure looks sets a floor on log-loss and conformal set size.
2. **Label ambiguity**: Boundary plays (match-zone vs. man, late rotations, hybrid shells) can yield reasonable disagreement even among human charterers.
3. **Vision quality**: Missing players (`countOk=False`), failed field registration (`homographyOk=False`), occlusion, or broadcast camera cuts (`degraded=True`) propagate upstream error.
4. **Model variance**: Finite training data, feature-set choices, and regularization produce epistemic variance across folds and architectures.
5. **Distribution drift**: Seasonal scheme shifts, personnel injuries, opponent tendencies, and rule/meta changes shift feature and label marginals over time.
6. **Finite-game estimation**: Play-level metrics treat plays from the same game as independent; clustered game-level resampling is required to avoid understating variance.

## 3. Calibration Gates

Evaluate models with `computeEceAdaptive(probs, labels, nBins=10)` (equal-mass adaptive bins, clipped probabilities), tracking **ECE**, **Brier score**, and **log-loss** jointly:

- **Hard gate**: Adaptive ECE `<= 0.03` on held-out calibration/test splits for binary heads (Run/Pass, Man/Zone) and `<= 0.05` for multiclass coverage heads.
- **Proper scoring rule check**: No deployment of a recalibrated model that degrades log-loss or Brier score materially relative to the uncalibrated baseline.
- **Reference context**: Dirichlet-soft calibration ECE improvements reported in prior calibration studies (e.g., ~0.005–0.015 reductions on multiclass tabular/vision tasks) are *external literature reference — NOT measured in this repo*.

## 4. Conformal Prediction & Selective Abstention Roadmap

1. **Phase A (implemented in `src/uncertaintyTools.py`)**:
   - **RAPS** (`computeRapsConformalSets`): Regularized Adaptive Prediction Sets with finite-sample quantile `min(1.0, ceil((n_cal + 1) * (1 - alpha)) / n_cal)`. Track `singletonRate`, `meanSetSize`, `medianSetSize`, `p90SetSize`, and `qHat`.
   - **Risk-coverage** (`computeSelectiveRiskCoverage`): Sort by max predicted probability descending; report `AURC` and accuracy at 50/70/80/90/100% coverage.
   - **Abstention policy** (`decideAbstention`):
     - `ABSTAIN` (`abstain=True`): hard input/drift failure (`not countOk`, `not homographyOk`, `degraded`, or `driftFlag`).
     - `AMBIGUOUS` (`abstain=True`): valid input, but `conformalSetSize > maxSetSize` (default `3`) or `topProb < minTopProb` (default `0.35`).
     - `LEAN` (`abstain=False`): all gates pass.
2. **Phase B (next)**: **Mondrian (group-conditional) RAPS** stratified by down-and-distance bucket, personnel grouping, or defensive shell family to prevent under-coverage on rare coverages.
3. **Phase C (future)**: **Adaptive Conformal Inference (ACI)** with online `alpha_t` updates across weeks to maintain rolling empirical coverage under temporal shift.

## 5. Double-Label Audit Plan

- **Sample**: Randomly draw stratified plays across teams, downs, and predicted-ambiguity strata (oversampling high conformal set sizes).
- **Agreement metrics**: Compute pairwise Cohen's `κ` for 2 raters, Fleiss' `κ` for 3+ raters, and Krippendorff's `α` when missing/abstained labels occur.
- **Soft targets**: Retain normalized rater vote distributions (e.g., `[0.5, 0.5, 0, ...]`) on disputed plays for soft-label evaluation and calibration stress-testing rather than forcing arbitrary hard tie-breaks.

## 6. Drift Alarms

Monitor weekly or rolling game windows relative to the training/reference window:

| Signal | Metric / Helper | Warn | Alarm (`driftFlag=True`) |
| --- | --- | --- | --- |
| Feature / prediction shift | `computePsi(expectedDist, actualDist)` | `0.10 <= PSI < 0.20` | `PSI >= 0.20` |
| Rolling calibration / loss slope | Linear slope of ECE or log-loss over last `k` weeks | Positive trend, `p < 0.10` | Sustained positive trend for 2+ windows |
| Conformal coverage | Empirical `1 - alpha` coverage on labeled arrivals | `< (1 - alpha) - 0.03` | `< (1 - alpha) - 0.05` |

> Prior-shift examples (e.g., multi-season man-coverage rate swings of 5–10 percentage points) and hierarchical Brier score benchmarks cited in sports analytics papers are *external literature reference — NOT measured in this repo*.

## 7. Grouped Game Bootstrap Protocol

Because plays within the same game share game script, opponent matchup, weather, and officiating context, use `groupedGameBootstrapCi(valuesByGame, nBoot=2000, seed=42, alpha=0.05)` to resample whole games with replacement:

- Always report `(point, low, high, nGames)` alongside play counts (`nObs`).
- Use a fixed seed (`42`) for reproducible CI comparisons across model revisions.
- Treat wide intervals (such as the current vision pilot Wilson 95% CI of `39–77%` at `13/22`) as evidence to abstain or expand labeling rather than to draw sharp accuracy claims.
