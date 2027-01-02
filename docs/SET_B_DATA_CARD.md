# Set B Data Card (Aggregate Only)

Date: 2027-01-02
Label policy version: `set_b_helmet_v1`
Split algorithm: `group_hash_sha256_v1` (seed `20270102`)
Canonical family: `nfl_kaggle_helmet`
Status: **Pilot split frozen** (`test_gold` has 100 images / 1,976 boxes; below Fragment 01 full-gold minimum of 500 images / 5,000 boxes due to Kaggle per-minute download rate limiting during initial fetch).

## 1. Purpose

Set B provides real NFL broadcast-adjacent helmet bounding boxes to benchmark existing detectors (`gridiron_yolov8.pt`, `yolov8n.pt`, and synthetic `setA_detector.pt` as domain-gap control) and to train a CPU-limited 1-class auxiliary helmet detector. Set B is strictly separate from synthetic Set A player detection and from Big Data Bowl 2025 tabular modeling.

## 2. Sources and Rights

| Competition Title | Slug | Rules URL | Owner Accepted | CLI Verified | Data Access and Use | Redistributable |
| --- | --- | --- | --- | --- | --- | --- |
| NFL Health & Safety - Helmet Assignment | `nfl-health-and-safety-helmet-assignment` | https://www.kaggle.com/competitions/nfl-health-and-safety-helmet-assignment/rules | 2027-01-02 | 2027-01-02 | Conservative equivalent (`Competition-Use Only`, pending direct browser copy of rules text) | No |
| NFL 1st and Future - Impact Detection | `nfl-impact-detection` | https://www.kaggle.com/c/nfl-impact-detection/rules | 2027-01-02 | 2027-01-02 | `Competition-Use Only` | No |

Detailed ledger: [DATA_RIGHTS_SET_B.md](DATA_RIGHTS_SET_B.md).

## 3. Scope and Impact-Oversampling Warnings

- **Helmet boxes only (Track H):** Set B labels locate helmets, NOT full-body players, NOT offense/defense team identity in `image_labels.csv`, NOT pre-snap formations, and NOT defensive coverage, shell, or blitz labels.
- **Impact oversampling:** Both competitions derive from video sequences that oversample impact plays. Do not use Set B to infer NFL helmet impact incidence.
- **Cross-competition duplication proof:** `image_labels.csv` (`11,328,908 B`, `193,736` rows, `9,947` unique images) is byte-for-byte identical across both competitions (SHA-256 `31e5cccfe03dde8ba71addd4ce414449a2a10e07a149b6ef89b0044a95918c42`). Deduplicated to one canonical entry per image.

## 4. Inventory and Conversion Aggregate (`helmet_stills` Lane A)

All raw and processed files live exclusively in gitignored local directories (`data/raw/kaggle/`, `data/processed/kaggle_set_b/`, `data/manifests/kaggle_set_b/`, `artifacts/kaggle_set_b/`).

| Metric | Value |
| --- | ---: |
| Input CSV rows (combined across both identical CSVs) | 387,472 |
| Deduplicated unique CSV rows | 193,736 |
| Unique images discovered locally | 586 |
| Rows for locally present images | 12,740 |
| Boxes kept (on-field class 0 `helmet`) | 11,530 |
| Boxes dropped by policy (`Helmet-Sideline`) | 1,203 |
| Boxes dropped invalid (`width_below_min: 4`, `height_below_min: 3`) | 7 |
| Images skipped (duplicate / empty after policy) | 0 / 0 |
| Images written | 586 |

Reconciliation: `11,530 kept + 1,203 policy-dropped + 7 invalid-dropped = 12,740 rows_for_present_images`.

### Still Label Policy (`set_b_helmet_v1`)

| Source Label | Action | Raw Count (Present 586 Images) |
| --- | --- | ---: |
| `Helmet` | keep (class 0) | 8,233 |
| `Helmet-Blurred` | keep (class 0) | 2,382 |
| `Helmet-Partial` | keep (class 0, if `>= 4x4 px`) | 497 |
| `Helmet-Difficult` | keep (class 0) | 425 |
| `Helmet-Sideline` | drop | 1,203 |

## 5. Split Design and Leakage Proof

- **Group key:** `nfl_kaggle_helmet|<gameKey>|<playID>` (play-grouped, both Sideline and Endzone views of the same play share a split).
- **Hash rule:** SHA-256 of canonical string `set_b_split_v1|20270102|helmet_stills|nfl_kaggle_helmet|<gameKey>|<playID>`, first 8 bytes unsigned big-endian mod 10,000 (`<7000` train, `<8500` val, `>=8500` test_gold).
- **Freeze note:** `gold_manifest.local.jsonl` SHA-256 prefix `1ea9b55ae08256a7` (full hash stored locally in `data/manifests/kaggle_set_b/conversion_report.local.json`).

| Split | Groups | Images | Kept Boxes | Status |
| --- | ---: | ---: | ---: | --- |
| `train` | 361 | 413 | 8,110 | Training only |
| `val` | 60 | 73 | 1,444 | Baseline/threshold/checkpoint selection |
| `test_gold` | 83 | 100 | 1,976 | Locked pilot evaluation split |

Leakage assertions (all failed closed in `scripts/kaggle_set_b_convert.py`):
- `group_key_overlap`: `0`
- `sha256_overlap`: `0`
- `original_filename_overlap`: `0`
- `duplicate_cluster_overlap`: `0`
- `passed`: `true`

## 6. Known Limitations

1. **Pilot sample size:** 586 downloaded stills (100 `test_gold` images / 1,976 boxes) falls short of the full 500-image / 5,000-box gold minimum because Kaggle per-minute API rate limiting throttled bulk individual-file fetches. Full archive acquisition remains deferred.
2. **No perceptual near-duplicate clustering run in v1:** Exact SHA-256 and `gameKey|playID` grouping were enforced; perceptual hash clustering was not run.
3. **Lane B video frames paused:** `train_labels.csv` for both competitions is inventoried locally (50 games, 60 plays, 120 videos, 52,142 frames), but video conversion is gated behind `video_frame_index_verified: false` until frame-offset overlay proof is performed.
4. **No full-body player boxes, team labels, or coverage labels:** Cannot measure player-body IoU@0.50 mAP, jersey team accuracy, or defensive coverage accuracy from Set B stills.

## 7. Reproduction (Authorized Kaggle Account Required)

```bash
python scripts/kaggle_set_b_inventory.py --competition all
python scripts/kaggle_set_b_convert.py --lane helmet_stills --overwrite
python scripts/kaggle_set_b_audit.py
python -m pytest -q tests/test_kaggle_set_b_data.py
```

No Set B images, videos, raw label CSVs, overlays, per-image predictions, or trained weights are included in this repository.

## 8. Approved vs Forbidden Claim Language

- **Approved:** "Set B helmet data access was verified locally under Kaggle competition terms. A play-grouped, leakage-checked helmet still pilot dataset (586 images, 11,530 kept on-field boxes) was built locally. No Set B images, labels, or weights are included in the repository."
- **Forbidden:** "Broadcast player detection validated on Kaggle NFL data", "real broadcast coverage accuracy", "open dataset / CC BY", or "game-held-out gold standard" for this play-grouped pilot split.
