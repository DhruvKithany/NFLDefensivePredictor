# EPA & Modeling Engineering Plan

> **Status:** *Planned roadmap — not yet implemented.*  
> Every architecture, objective, calibration layer, and acceptance gate below describes future engineering work and does **not** represent current deployed model behavior.

---

## 1. Diagnosis: Why `Deep Pass` Currently Ranks #1 Across All 11 Plays

The current EPA recommender exhibits a structural ranking collapse: `Deep Pass` surfaces as the top-ranked play family across all 11 sample plays. Three compounding issues explain this:

1. **Realized-depth selection bias.** Historical play outcomes are conditioned on the *realized* throw depth (e.g., completions/attempts that actually traveled deep after protection held and a target broke open), rather than the *pre-snap intent* of calling a deep pass. Deep targets that ended in sacks, throwaways, checkdowns, or immediate pressure are systematically pulled into shorter buckets or other play labels.
2. **No propensity overlap gating.** The current point-estimate scorer extrapolates freely into play-type × situation cells that are rarely or never called in the observed data (no overlap check against an estimated behavior policy \(\pi_0(a \mid x)\)). High-variance rare cells therefore dominate argmax ranking.
3. **Near-mean regression signal.** On the current holdout split, the EPA regressor achieves RMSE `1.3689` vs. a constant mean baseline RMSE of `1.3793` (only `0.0104` RMSE improvement). With such a narrow signal-to-noise margin, small systematic biases in the play-family intercepts dictate the entire ranking order.

**Key takeaway:** Ranking plays by raw point-predicted EPA without causal overlap diagnostics, outcome-uncertainty intervals, or pre-snap intent labels will consistently over-promote high-variance `Deep Pass` calls.

---

## 2. Coherent Hierarchical Coverage Leaves

*Planned roadmap — not yet implemented.*

Rather than training independent classifiers for `Man/Zone`, `Shell` (`1-high` / `2-high` / `0-high`), and specific coverage family—which can emit logically contradictory predictions (e.g., `Cover-2` paired with `1-high` or `Man`)—replace independent heads with a single mutually exclusive leaf taxonomy:

- **Leaf classes (7):** `Cover-0`, `Cover-1`, `Cover-2`, `Cover-3`, `Cover-6`, `Quarters`, `Other`
- **Deterministic rollups:**
  - `Man/Zone` = sum of leaf probabilities mapped to Man (`Cover-0`, `Cover-1`) vs. Zone (`Cover-2`, `Cover-3`, `Cover-6`, `Quarters`, `Other` split or marked ambiguous).
  - `Shell` = deterministic sum over leaves grouped by safety shell (`0-high`, `1-high`, `2-high`, `split/other`).
- **Training objective:** Cross-entropy over the 7 leaves plus optional hierarchical consistency penalty (Brier or KL) against ground-truth rollup labels so both leaf-level and coarse-level calibration stay aligned.

---

## 3. Matched Vision-Corruption Training

*Planned roadmap — not yet implemented.*

Downstream pre-snap tracking models trained only on clean Next Gen Stats / Big Data Bowl coordinates degrade sharply under broadcast-vision projection errors. Future training pipelines will apply a matched corruption curriculum mirroring measured Phase 3 error modes:

| Corruption | Parameter Range | Failure Mode Modeled |
| --- | --- | --- |
| Homography warp | Projective corner jitter + mild pitch/yaw perturbation | Camera calibration & line-detection drift |
| Lateral compression | Scale factor `0.60–1.00` across field width | Wide/sideline perspective foreshortening |
| Longitudinal shift | `±5 yd` along line of scrimmage / depth axis | Mis-indexed yardline or LOS offset |
| Trench / deep cluster dropout | Random drop of OL/DL cluster or deep safety cluster | Occlusion, off-screen safeties, bottom-band masking |
| Team assignment flips | Random swap of offense/defense IDs on ambiguous jerseys | Low-margin jersey color classification |

**Evaluation requirement:** Every model candidate must be evaluated on both (a) clean tracking holdout and (b) a fixed synthetic-corruption benchmark + real broadcast gold subset.

---

## 4. Outcome-Distribution EPA, Propensity Overlap & Policy Contrast

*Planned roadmap — not yet implemented.*

Replace single-number expected EPA ranking with an uncertainty-aware, overlap-gated causal estimator:

### 4.1 Outcome-Distribution EPA
- Predict full conditional outcome distributions (quantile heads, mixture density, or discretized EPA bins) rather than only `E[EPA | x, a]`, enabling tail-risk reporting (e.g., negative-play/turnover probability, 1st-down/conversion probability) alongside expected value.

### 4.2 Propensity Overlap Tiers
Estimate a cross-fitted behavior policy \(\hat{\pi}_0(a \mid x)\) for each play family `a` given pre-snap state `x`:

| Tier | Propensity Threshold | UI / Ranking Behavior |
| --- | --- | --- |
| **Strong support** | \(\hat{\pi}_0(a \mid x) \ge 0.10\) | Eligible for full recommendation and policy contrast |
| **Weak support** | \(0.03 \le \hat{\pi}_0(a \mid x) < 0.10\) | Flagged with low-support warning; excluded from confident top-1 claim |
| **Unsupported** | \(\hat{\pi}_0(a \mid x) < 0.03\) | Masked from ranking; never extrapolated into top recommendation |

### 4.3 Cross-Fitted Doubly Robust (AIPW) Policy Contrast
- Estimate pairwise contrasts \(\Delta(a, b \mid x)\) between supported play families using cross-fitted augmented inverse probability weighting (AIPW) with game-grouped folds to prevent leakage.
- Compute bootstrap or influence-function 95% confidence intervals.
- **Decision rule:** Emit **`"no clear edge"`** whenever the confidence interval for the contrast crosses zero, instead of forcing a brittle #1 pick.

---

## 5. Calibration, Conformal Sets & Selective Abstention

*Planned roadmap — not yet implemented.*

1. **Post-hoc probability calibration:** Fit temperature scaling, Platt scaling, and Dirichlet calibration on a dedicated game-grouped calibration fold; report ECE, Brier score, and log-loss before and after calibration.
2. **Split conformal prediction sets:** Wrap the calibrated hierarchical coverage leaf probabilities with Adaptive Prediction Sets (APS) or Regularized APS (RAPS) to emit distribution-free coverage sets (e.g., target `1 - α = 0.90`).
3. **Selective abstention:** Abstain from emitting a definitive coverage or play-call recommendation when:
   - Propensity falls in the **unsupported** tier (`< 0.03`),
   - The conformal set spans conflicting high-level families beyond a configured size cap, or
   - Upstream vision confidence / team-count gates fail.

---

## 6. Execution Sequence

*Planned roadmap — not yet implemented.*

1. Build pre-snap intent / dropback-conditioned target definitions to eliminate realized-depth leakage.
2. Migrate coverage classifier to the 7-leaf hierarchical taxonomy with deterministic rollups.
3. Add matched vision-corruption augmentation suite with fixed seed evaluation splits.
4. Fit cross-fitted propensity + distributional EPA models and verify overlap tiers.
5. Wire temperature/Dirichlet calibration, split conformal APS/RAPS, and `"no clear edge"` abstention logic into evaluation reports before exposing any UI changes.
