# Role, Formation & Personnel Specification

This document defines the taxonomy, constraints, and roadmap for pre-snap role, formation, and personnel inference implemented in `src/pipeline/roleConstraints.py`.

## 1. Taxonomy Separation (Do Not Conflate)

The pipeline strictly separates four concepts that are commonly confused in football CV:

| Concept | Definition | Example |
| :--- | :--- | :--- |
| **Roster Position** (`rosterPosition`) | Canonical player depth-chart / identity label (`QB`, `RB`, `WR`, `TE`, `OL`, `DL`, `LB`, `DB`). | A tight end listed as `TE` on the roster remains `rosterPosition="TE"`. |
| **Alignment Role** (`alignmentRole`) | Geometric pre-snap role relative to the LOS and offensive core (`QB`, `OL`, `SKILL`, plus `on_line` vs `backfield` zone). | When that `TE` splits out wide, their alignment role is `SKILL` (`on_line` or `backfield`). |
| **Personnel** (`personnel`) | Offensive grouping counted by **roster positions** (`<RB><TE>`). | A detached `TE` split out wide is **still 12 personnel** (1 RB, 2 TE, 2 WR), not 11 personnel. |
| **Formation** (`formation`) | Geometric arrangement/shell of the 11 players on the field. | `shotgun`, `under_center`, `empty`, `trips`, `twins`, `two_high`, `single_high`. |

> Every output from `solveJointOffenseRoles` carries the caveat: `"alignment role only; roster position is separate"`.

## 2. Offense & Defense Taxonomies

### Offense
- **Coarse alignment roles**: `QB`, `OL`, `SKILL` (plus `UNKNOWN` when abstaining on incomplete frames).
- **Vertical zone**: `on_line` vs `backfield` relative to `losX` (ball-centered frame, `x <= losX` is behind the LOS, offense faces `+x`).

### Defense
- **Coarse unit counts**: `DL`, `LB`, `DB`.
- **Package mapping** (`getDefensivePackage(dbCount)`):
  - `< 4` (and `>= 0`): `heavy`
  - `4`: `base`
  - `5`: `nickel`
  - `6`: `dime`
  - `7`: `quarter`
  - Invalid / missing / `None` / `< 0` / `> 7`: `unknown`

## 3. Hard vs. Soft Constraints

### Hard Constraints (Enforced on Full 11-Player Frames)
- **Offense**:
  - `QB == 1`
  - `OL in {5, 6}`
  - `line >= 7` (at least 7 players on the line of scrimmage)
  - `backfield <= 4` (at most 4 players in the backfield)
  - `total <= 11` (and `total == 11` required to avoid abstention)
- **Defense**:
  - `DL + LB + DB == 11`
  - All counts non-negative integers

### Abstention Policy
If `total != 11` (missing detections, occlusions, or non-standard frames), `validateOffenseConstraints`, `validateDefenseConstraints`, and `solveJointOffenseRoles` return `valid=False, abstain=True` with explicit `violations` rather than hallucinating impossible role assignments.

### Soft Priors
- Lateral centrality and distance to LOS guide joint `QB` / `OL` / `SKILL` assignment.
- Depth threshold (`lineDepthThreshold`, default `1.5` in normalized field units) is a soft initial classifier for `on_line` vs `backfield`; if fewer than 2 `SKILL` players fall within it, the closest-to-LOS backfield `SKILL` player(s) are promoted to satisfy `line >= 7`.
- **Jersey numbers as weak priors only**: Under modern NFL numbering rules, jersey ranges overlap heavily across positions (e.g., single digits and 10–19 worn by WRs, QBs, RBs, DBs, and LBs). Jersey OCR MUST ONLY be used as a soft Bayesian prior when available, **never as a hard filter** that overrides geometry or identity tracking.

## 4. Pose Gating Guidance

When pre-snap stance/pose cues (e.g., 3-point stance vs upright, QB under center vs shotgun) are added in later phases:
- **Recommended**: **RTMPose** (Apache-2.0 license, commercially permissive and fast for multi-person broadcast crops).
- **Avoid**: **OpenPose** (non-commercial research license restricts commercial/product deployment).

Pose predictions should act as confidence-weighted soft features feeding the role solver, gated by player crop visibility and keypoint confidence scores.

## 5. CP-SAT / MILP Alpha Roadmap

The current pure-NumPy solver in `src/pipeline/roleConstraints.py` provides a deterministic, zero-dependency baseline that guarantees valid alignment outputs on full 11-player frames. Future alpha upgrades can replace the greedy two-step assignment with a joint combinatorial solver (e.g., OR-Tools CP-SAT or SciPy MILP):
1. Encode per-player role log-likelihoods from geometry, motion, pose (RTMPose), and weak jersey priors as objective coefficients.
2. Encode NFL hard rules (`sum(QB) == 1`, `sum(OL) in {5, 6}`, `sum(line) >= 7`, `sum(backfield) <= 4`, `sum(DL+LB+DB) == 11`) as linear constraints.
3. Add temporal consistency penalties across pre-snap frames (snap-10 to snap-1) to prevent role flickering while respecting legal pre-snap motion.
4. Preserve abstention when detection count `!= 11` or solver confidence falls below threshold.

## 6. External Benchmarks (Honesty Note)

The following figures are cited strictly as **external literature reference — NOT measured in this repo**:
- **Madden-style synthetic / broadcast alignment & formation benchmarks** (e.g., 84.8% / 98.52% reported in external papers): *external literature reference — NOT measured in this repo*.
- **SoccerNet game-state / tracking benchmarks** (e.g., GS-HOTA 22.26 / 56% reported in external literature): *external literature reference — NOT measured in this repo*.

This repo's local verification currently covers only the deterministic unit tests in `tests/test_role_constraints.py`.
