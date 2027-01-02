# Disguise & Motion Specification (Part 4)

> **Honesty & Scope Note:** This specification defines feature schemas and modeling protocols for pre-snap disguise and motion-response analysis. Any external benchmark or NFL statistic cited below is explicitly marked as **"external literature reference — NOT measured in this repo"**. No quarterback read, gaze, or eye-tracking inference is claimed from broadcast frames.

## 1. Shown vs. Played Shell Schema

Implemented in `src/pipeline/disguiseMotion.py` (`buildShownVsPlayedSchema()`). Separating pre-snap appearance from post-snap realization prevents leaking future rotation into pre-snap features and gives explicit supervision targets for disguise detection.

- **`shownShell`**: `Two-High`, `Single-High`, `Ambiguous`, `Unknown`
- **`playedShell`**: `Two-High`, `Single-High`, `Cover 0`, `Ambiguous`, `Unknown`
- **`rotationClass`**: `none`, `two-one`, `one-two`, `press-bail`, `cloud`, `robber`, `other`
- **`temporalCheckpoints`**: `line-set`, `pre-motion`, `post-motion`, `snap`, `snap+0.5s`, `snap+1.0s`

**External context:** Roughly **36%** of NFL pass plays showed coverage disguise in Weeks 1–6 of the 2024 season *(external literature reference — NOT measured in this repo)*. Team-level disguise rates vary substantially across defensive coordinators *(external literature reference — NOT measured in this repo)*.

## 2. Corner Cushion & Safety Rotation Features

### Corner Cushion (`computeCornerCushionFeatures`)
- **Cushion**: Euclidean distance (yards) from each defender to the nearest offensive receiver.
- **Press flag**: `True` when `cushion <= 2.0` yd and `|x - losX| <= 1.5` yd.
- **Leverage**: `inside` (`|def_y| < |rec_y|`), `outside` (`|def_y| > |rec_y|`), or `head-up` (`|def_y - rec_y| <= 0.25` yd), measured relative to field center (`y = 0`).
- **Summary**: `pressCount`, `avgCushion`.

### Safety Shell Disguise (`computeSafetyShellDisguise`)
- Selects the deepest and second-deepest defenders by `x - losX`.
- Computes `depthDiff` and `lateralSeparation`.
- Assigns `shownShell` and `showNothingAmbiguous` (`True` when depths are close/ambiguous or fewer than 2 defenders are at least `8.0` yd deep).
- Tracks post-snap rotation deltas across `snap -> snap+0.5s -> snap+1.0s` to label `rotationClass` without using post-snap coordinates in pre-snap inference.

## 3. Motion-Response Tells & HMM Protocol

**Core Caveat:** *Motion leans, never proves.* A defender shadowing motion raises man-coverage probability, while a zone pass-off raises zone probability, but defenses routinely dress man with bump/switch rules and zone with carry rules.

### Geometric Tell Features (`computeMotionTellFeatures`)
- `maxOffLateralDisplacement`: max `|Δy|` across aligned offensive players.
- `crossCenterFlag`: `True` when the primary mover crosses `y = 0`.
- `nearestDefenderSwitchCount`: number of offensive players whose nearest defender changes between pre-motion and post-motion.
- `followingRatio`: projection of the mover's nearest pre-motion defender displacement onto the mover's displacement vector (`1.0` = exact shadow).
- `assignmentEntropyProxy`: normalized entropy in `[0, 1]` over defenders' positive alignment with the mover (low = concentrated / man-leaning; high = diffuse / zone-leaning).

### Motion-Response HMM
- **Hidden states**: e.g., `Man-Follow`, `Zone-PassOff`, `Safety-Roll`, `Static-Hold`.
- **Observations**: per-step displacement alignment, lateral distance to mover, switch events, and shell-depth drift.
- **Leakage rule**: HMM transition and emission parameters **must be fit strictly inside train folds and frozen at decode time** on validation/test folds. Never refit HMM parameters on validation or test tracking sequences.

**External context:** Top Big Data Bowl motion/coverage solutions reported ~**89% / 93%** validation/benchmark figures on their specific task formulations *(external literature reference — NOT measured in this repo)*.

## 4. Factorized Matchup Assignment

Rather than pooling all 11 defenders indiscriminately, future graph/attention encoders can factorize player-to-player edges into:
1. **Receiver–Defender assignment logits** (cushion, leverage, following ratio, switch indicator).
2. **Safety-shell rotation logits** (deep-pair depth diff, lateral separation, post-snap roll velocity).
3. **Front/pressure logits** (LOS alignment, mug/walk-up indicators, edge-rush trajectory).

Factorizing reduces spurious correlations between unrelated alignment features (e.g., an off-ball linebacker's lateral shift corrupting a boundary corner's press classification).

## 5. Blitz & Simulated Pressure Framing

Disguise extends to the front: showing 5–6 defenders on the LOS while dropping 1–2 into hook/flat zones (simulated pressure) or bringing a late slot/safety blitzer. Evaluate rush counts strictly at `snap+0.5s` / `snap+1.0s` as realized targets separate from pre-snap `shownFront` indicators.

## 6. Time-Curve Evaluation

All coverage and disguise classifiers should be evaluated as a **time curve** across the canonical checkpoints:

`line-set` → `pre-motion` → `post-motion` → `snap` → `snap+0.5s` → `snap+1.0s`

Report calibration (Brier / log-loss) and macro-F1 at each checkpoint separately so gains from motion tells (pre-motion → post-motion) and post-snap rotation (snap → snap+1.0s) are transparent and never conflated into a single post-snap score.
