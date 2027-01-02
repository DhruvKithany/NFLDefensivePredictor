# Coverage and Defensive Label Ontology

This document records the exact label orders, source columns, derivation rules, and interpretation caveats for all 6 prediction heads inside `models/phase2Bundle.joblib`. All label orders below were verified read-only directly against `models/phase2Bundle.joblib`, `src/phase1Features.py`, `src/phase2Features.py`, `src/phase2Train.py`, and `models/phase2Metrics.json`.

## Summary of Bundle Heads

| Head Key | Num Classes | Exact `classes` Order (Index 0..K-1) | Training Subset | Source Column / Rule |
| --- | ---: | --- | --- | --- |
| `shell` | 3 | `["Other", "Single-High", "Two-High"]` | `isDropback == True` | `deriveShellLabel(pff_passCoverage)` |
| `manZone` | 3 | `["Man", "Other", "Zone"]` | `isDropback == True` | `pff_manZone.fillna("Other")` |
| `coverage` | 7 | `["Cover-0", "Cover-1", "Cover-2", "Cover-3", "Cover-6", "Other", "Quarters"]` | `isDropback == True` | `mapCoverageGroup(pff_passCoverage)` |
| `blitz` | 2 | `["NoBlitz", "Blitz"]` | `isDropback == True` | `int(numPassRushers >= 5)` |
| `runBox` | 3 | `["Heavy(8+)", "Light(<=6)", "Standard(7)"]` | `isPass == 0` | Bucketed clean `boxCount` |
| `runFront` | 3 | `["3-Down", "4-Down", "5-Down"]` | `isPass == 0` | `deriveFrontLabel(dlCount, boxCount)` |

Feature matrix schema and exact 50-column order are pinned in [phase2FeatureSchema.json](../models/phase2FeatureSchema.json).

---

## Shown vs. Played Distinction

A critical ontological distinction governs all four dropback heads (`shell`, `manZone`, `coverage`, `blitz`):

- **Played (actual) labels:** `pff_passCoverage`, `pff_manZone`, and `wasInitialPassRusher` in NFL Big Data Bowl 2025 reflect what the defense **actually executed** on the play, not merely the static pre-snap alignment shell shown before the snap.
- **Pre-snap input features:** The 50 features in `src/phase2Features.py` are computed from a single pre-snap snapshot (`offCoords`, `defCoords`).
- **Implication:** Pre-snap disguises (for example, rotating from a two-high look into Cover-3 post-snap, or showing mugged linebackers who bail at the snap) create irreducible ambiguity between the shown alignment and the played label. Predictions from `phase2Bundle.joblib` should be communicated as probabilistic estimates of the post-snap call given the pre-snap geometry, not deterministic labels of what is visually drawn on the frame.

By contrast, `runBox` and `runFront` are computed purely from the clean pre-snap coordinates themselves (see the tautology warning below).

---

## Detailed Head Definitions

### 1. `shell`
- **Exact label order:** `["Other", "Single-High", "Two-High"]`
- **Source:** `pff_passCoverage` passed through `deriveShellLabel()` in `src/phase2Features.py`.
- **Mapping rules:**
  - `Single-High`: `Cover-1`, `Cover-1 Double`, `Cover-3`, `Cover-3 Seam`, `Cover-3 Cloud Left`, `Cover-3 Cloud Right`, `Cover-3 Double Cloud`
  - `Two-High`: `Cover-2`, `Quarters`, `Cover 6-Left`, `Cover-6 Right`, `2-Man`
  - `Other`: everything else, including `Cover-0`, missing values (`NaN -> "Other"`), and miscellaneous PFF tags (e.g., Prevent, Bracket, Goal Line, Red Zone, Miscellaneous).
- **Note on sorting:** Classes are sorted alphabetically by `sorted(unique())` in `src/phase2Train.py`.

### 2. `manZone`
- **Exact label order:** `["Man", "Other", "Zone"]`
- **Source:** `pff_manZone` in `plays.csv`, via `df["pff_manZone"].fillna("Other").astype(str)` in `src/phase1Features.py`.
- **`Other` class composition:** Missing/null `pff_manZone` values and any non-`Man` / non-`Zone` raw values recorded by PFF.
- **Note on sorting:** Classes are sorted alphabetically in `src/phase2Train.py`.

### 3. `coverage`
- **Exact label order:** `["Cover-0", "Cover-1", "Cover-2", "Cover-3", "Cover-6", "Other", "Quarters"]`
- **Source:** `pff_passCoverage` passed through `mapCoverageGroup()` in `src/phase1Features.py`.
- **Mapping rules:**
  - `Cover-0`: `Cover-0`
  - `Cover-1`: `Cover-1`, `Cover-1 Double`
  - `Cover-2`: `Cover-2`
  - `Cover-3`: `Cover-3`, `Cover-3 Seam`, `Cover-3 Cloud Left`, `Cover-3 Cloud Right`, `Cover-3 Double Cloud`
  - `Cover-6`: `Cover 6-Left`, `Cover-6 Right`
  - `Quarters`: `Quarters`
  - `Other`: missing values (`NaN -> "Other"`) and all unmapped `pff_passCoverage` labels, notably including `2-Man`, as well as any rare/special labels (e.g., Prevent, Bracket, Goal Line, Red Zone, Miscellaneous).
- **UI note:** `src/pipeline/explain.py` provides `buildCoverageTop5PlusOther()`, which merges the lowest-ranked classes into `Other` for display. That display helper must not be confused with the 7-class model output vector order.

### 4. `blitz`
- **Exact label order:** `["NoBlitz", "Blitz"]` (index `0` = `NoBlitz`, index `1` = `Blitz`; note this is NOT alphabetical, it is hardcoded in `src/phase2Train.py`).
- **Source:** `player_play.csv` column `wasInitialPassRusher`, summed per `(gameId, playId)` as `numPassRushers` in `src/phase1Features.py`.
- **Definition:** `isBlitz = int(numPassRushers >= 5)`. Plays with 0 to 4 initial pass rushers are labeled `NoBlitz`; plays with 5 or more initial pass rushers are labeled `Blitz`.
- **Caveat:** Because `wasInitialPassRusher` is an actual post-snap rush indicator, simulated pressures (showing 5-6 on the line, dropping 1-2, rushing 4) are labeled `NoBlitz`, while hidden/delayed fifth rushers are labeled `Blitz`.

### 5. `runBox`
- **Exact label order:** `["Heavy(8+)", "Light(<=6)", "Standard(7)"]` (alphabetical sort of the three bucket strings in `src/phase2Train.py`).
- **Source:** Computed directly in `src/phase2Train.py` from `cleanAllFeats["boxCount"]`:
  - `boxCount <= 6` -> `"Light(<=6)"`
  - `boxCount == 7` -> `"Standard(7)"`
  - `boxCount >= 8` -> `"Heavy(8+)"`
- **Definition of `boxCount`:** In `src/phase2Features.py`, number of defenders satisfying `(x <= 5.0) & (abs(y) <= 6.5)` in canonical LOS-relative yards.

### 6. `runFront`
- **Exact label order:** `["3-Down", "4-Down", "5-Down"]`
- **Source:** Computed directly in `src/phase2Train.py` via `deriveFrontLabel(dlCount, boxCount)` in `src/phase2Features.py`:
  - `dlCount >= 5` -> `"5-Down"`
  - `dlCount == 4` -> `"4-Down"`
  - else (`dlCount <= 3`) -> `"3-Down"`
- **Definition of `dlCount`:** Number of defenders satisfying `(x <= 2.5) & (abs(y) <= 6.0)` in canonical LOS-relative yards.
- **Implementation note:** `deriveFrontLabel(dlCount, boxCount)` accepts `boxCount` as a parameter in its signature, but only branches on `dlCount`.

---

## Run Box and Run Front Tautology Warning

> **Important:** `runBox` and `runFront` are **tautological targets** on clean coordinates. Their ground-truth labels are deterministic functions of `boxCount` and `dlCount`, which are themselves present in the 50-feature input vector.

This explains the stark gap recorded in `models/phase2Metrics.json`:
- `runBox_noAug_cleanTest`: accuracy `1.0` (`logLoss = 0.0`)
- `runBox_withAug_cleanTest`: accuracy `0.999` (`logLoss = 0.0335`)
- `runBox_noAug_noisyTest`: accuracy `0.6062` (`logLoss = 6.1498`)
- `runBox_withAug_noisyTest`: accuracy `0.6563` (`logLoss = 0.791`)
- `runFront_noAug_cleanTest`: accuracy `1.0` (`logLoss = 0.0001`)
- `runFront_withAug_cleanTest`: accuracy `0.999` (`logLoss = 0.0583`)
- `runFront_noAug_noisyTest`: accuracy `0.3096` (`logLoss = 9.2983`)
- `runFront_withAug_noisyTest`: accuracy `0.6152` (`logLoss = 0.8765`)

On clean tracking data, both heads merely reconstruct a threshold rule over `boxCount` and `dlCount`. Their real operational signal is only as a **denoising / robustness head** under coordinate noise, dropout, and geometry errors, and they must never be cited as independent predictive benchmarks of defensive recognition quality.

---

## Can `shell` or `manZone` Be Derived from `coverage`?

### `shell` from `coverage`: Partially, NOT exactly invertible
Mapping each explicit class of the 7-class `coverage` head:
- `Cover-1` -> `Single-High`
- `Cover-3` -> `Single-High`
- `Cover-2` -> `Two-High`
- `Quarters` -> `Two-High`
- `Cover-6` -> `Two-High`
- `Cover-0` -> `Other` (not placed in `singleHigh` or `twoHigh` by `deriveShellLabel`)
- `Other` -> **Ambiguous.** `mapCoverageGroup()` collapses `2-Man` into `coverage = "Other"`, whereas `deriveShellLabel()` maps `2-Man` to `shell = "Two-High"`. Therefore `coverage = "Other"` mixes `Two-High` plays with truly `Other` plays, making an exact deterministic derivation of `shell` from the 7-class `coverage` head impossible.

### `manZone` from `coverage`: Partially correlated, NOT deterministically derivable
- `Cover-0` and `Cover-1` generally correspond to `Man`, while `Cover-2`, `Cover-3`, `Cover-6`, and `Quarters` generally correspond to `Zone` (or match-zone).
- However, `coverage = "Other"` mixes `2-Man` (a Man coverage) with zone/prevent/special coverages, and `manZone` comes directly from PFF's independent `pff_manZone` annotation rather than a deterministic lookup on `coverageGroup`.
- Therefore, consumers should treat `shell`, `manZone`, and `coverage` as separate model heads rather than summing or overriding one head strictly from another, and any consistency checks between heads should be treated as soft diagnostics rather than hard identities.
