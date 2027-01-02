# Set B Downstream Integration Status (Part 17 Fragment 03)

Status: **EXPERIMENTAL (Layer D UNMEASURABLE / 13/22 pilot NOT replaced)**
Date: 2027-01-02
Branch: `part17/setb-integration` (from `c5245b2`)

## 1. Honest Layer-by-Layer Verdict

| Layer | Question | Set B Status | Reason |
| --- | --- | --- | --- |
| Layer A (Geometry) | Broadcast pixel-to-yard homography error | **Infrastructure ready (`fieldGeometry.py`, `footpoints.py`)** | Named yard-line hypothesis scoring, `off_by_five_probability`, robust RANSAC, and helmet-center ground-projection guard implemented and unit-tested. Gold broadcast geometry annotations are deferred (not annotated). |
| Layer B (Team & Formation) | Jersey team assignment and 11v11 legality | **Not measurable on Set B stills** | `image_labels.csv` contains zero team labels (only helmet visibility category). Existing FOX 3-frame smoke check (`11v11`, Lab margins `0.6612`, `0.6399`, `0.5129`) remains separate. |
| Layer C (Oracle vs Vision Drift) | Probability drift under vision error | **Corruption module ready (`setbCorruption.py`)** | Deterministic global shift/scale, off-by-five shift, depth dropout, and team-flip corruption sampler implemented and tested; empirical calibration on broadcast errors deferred pending gold geometry/footpoint annotations. |
| Layer D (Labeled Coverage Accuracy) | Real-broadcast Shell, Man/Zone, Blitz, Coverage accuracy | **BLOCKED / UNMEASURABLE** | Zero defensive coverage, shell, man/zone, blitz, or confirmed pre-snap timing labels exist in either Set B competition. |

## 2. Replacement Decision for the 13/22 Pilot

- **13/22 replaced?** **NO.**
- **Canonical wording preserved:**
  > Vision-mapped pilot: Shell 13/22 (59.09%), Man/Zone 13/22 (59.09%), Blitz 11/22 (50.00%) on selected synthetic-render dropbacks (Wilson 95% CI approximately 39% to 77% for 13/22). Real-broadcast Shell, Man/Zone, Blitz, and Coverage accuracy remains unmeasured.
- **Failed replacement gates (Fragment 03 Section 13.2):**
  - Attempted Layer D plays: `0` (required `>= 200`).
  - Accepted Layer D plays: `0` (required `>= 150`).
  - Distinct Layer D games: `0` (required `>= 20`).
  - Confirmed pre-snap timing: `not available` in `image_labels.csv`.
  - Independent coverage/blitz/shell labels: `0` joined.

## 3. Infrastructure Added & Verified (Unit-Tested, Zero Retraining of Phase 2)

- `src/pipeline/fieldGeometry.py`: canonical field frame (`NFL_FIELD_WIDTH_YARDS = 53.333333`, `NFL_HASH_WIDTH_YARDS = 18.5 / 3.0`), `HomographyResult`, matrix normalization, yard-line identity hypotheses, `off_by_five_probability`, OpenCV RANSAC fitting, and attack-direction symmetry.
- `src/pipeline/footpoints.py`: `FootpointEstimator` refusing direct ground-plane projection for `helmet` boxes (`failure_reason = "helmet_box_cannot_project_directly_to_ground"`).
- `src/setbCorruption.py`: deterministic corruption sampler (disabled = exact clean copy unchanged).
- `models/phase2FeatureSchema.json`: pinned 50 canonical Phase 2 features directly from `models/phase2Bundle.joblib` (read-only) with tautology flags on `boxCount` -> `["runBox"]` and `dlCount` -> `["runFront"]`.
- `docs/COVERAGE_LABEL_ONTOLOGY.md`: verbatim head label orders and non-invertibility of `2-Man` (`coverage: "Other"` vs `shell: "Two-High"`).
- Tests: `tests/test_field_geometry.py`, `tests/test_footpoints.py`, `tests/test_setb_corruption.py`, `tests/test_phase2_schema.py` (`24 passed`).
- Neither `models/phase1Bundle.joblib` nor `models/phase2Bundle.joblib` was modified or retrained.
