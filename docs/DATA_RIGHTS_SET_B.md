# Data Rights Ledger: Kaggle Set B (NFL Helmet Detection)

This document records access status, license posture, allowed usage, and redistribution restrictions for the two Kaggle Set B competitions used locally in `NFLDefensivePredictor` Part 17 (`part17/setb-integration`).

**Summary policy:** **Zero redistribution.** Neither raw files, extracted video frames, derived crops, annotation labels, nor local manifests from Set B may be committed to git, published to static pages, or redistributed externally.

---

## 1. Competition Rights Entries

| Field | `nfl-health-and-safety-helmet-assignment` | `nfl-impact-detection` |
| --- | --- | --- |
| Source URL | `https://www.kaggle.com/competitions/nfl-health-and-safety-helmet-assignment` | `https://www.kaggle.com/competitions/nfl-impact-detection` |
| Source code | `ha` | `id` |
| Canonical family | `nfl_kaggle_helmet` | `nfl_kaggle_helmet` |
| Rules accepted by owner | Yes (2027-01-02) | Yes (2027-01-02) |
| CLI access verified | Yes (2027-01-02) | Yes (2027-01-02) |
| Rules / license category | Conservative equivalent to `Competition-Use Only` (pending direct browser copy of exact rules text) | `Competition-Use Only` |
| Allowed use | Local research, model training, and offline evaluation on owner machine only | Local research, model training, and offline evaluation on owner machine only |
| Redistributable | **no** | **no** |
| `public_frames_allowed` | **no** | **no** |
| `public_labels_allowed` | **no** | **no** |
| `public_weights_allowed` | `owner_decision_required` | `owner_decision_required` |
| Local raw root (gitignored) | `data/raw/kaggle/nfl-health-and-safety-helmet-assignment/` | `data/raw/kaggle/nfl-impact-detection/` |
| Local processed root (gitignored) | `data/processed/kaggle_set_b/` | `data/processed/kaggle_set_b/` |
| Local manifest root (gitignored) | `data/manifests/kaggle_set_b/` | `data/manifests/kaggle_set_b/` |

---

## 2. Notes on Shared Annotations and Deduplication

- Both competitions distribute `image_labels.csv` with identical byte content verified locally:
  - File size: `11328908` bytes
  - Row count: `193736` rows
  - Columns: `image, label, left, width, top, height`
  - SHA-256: `31e5cccfe03dde8ba71addd4ce414449a2a10e07a149b6ef89b0044a95918c42`
- Because exact duplicate frames can appear across both competitions, `scripts/kaggle_set_b_convert.py` assigns both competitions the canonical family `nfl_kaggle_helmet`, groups frames by `nfl_kaggle_helmet|<gameKey>|<playID>`, and deduplicates exact SHA-256 images before deterministic split assignment (`group_hash_sha256_v1`, seed `20270102`).
- Video annotation CSVs (`train_labels.csv`) differ in schema between competitions:
  - `ha`: `video_frame, gameKey, playID, view, video, frame, label, left, width, top, height, impactType, isDefinitiveImpact, isSidelinePlayer`
  - `id`: `gameKey, playID, view, video, frame, label, left, width, top, height, impact, impactType, confidence, visibility`
- Video frame extraction (Lane B) remains blocked until the frame indexing convention (`0`-based vs `1`-based) is verified against rendered video overlays.

---

## 3. Hard Compliance Rules

1. **No redistribution:** Do not commit, upload, attach, or publish any Set B images, video clips, extracted frames, bounding-box CSVs, YOLO `.txt` labels, or local manifest files (`*.local.json`, `*.local.jsonl`).
2. **Gitignore enforcement:** All Set B storage directories (`data/raw/kaggle/`, `data/interim/kaggle_set_b/`, `data/processed/kaggle_set_b/`, `data/manifests/kaggle_set_b/`, `artifacts/kaggle_set_b/`, `data/setB/`, `data/setb/`, `reports/detector/local_only/`) and media/weight extensions (`*.mp4`, `*.mov`, `*.avi`, `*.mkv`, `*.pt`, `*.pth`, `*.onnx`) must stay excluded from git.
3. **Model weights:** Trained detector weights derived from Set B data carry `public_weights_allowed = owner_decision_required`. Do not publish or commit them without explicit owner review against the competition rules text.
4. **Credentials:** Never store or log `kaggle.json`, access tokens, or API keys in scripts, manifests, docs, or git commits.
5. **Audit gate:** Run `.venv\Scripts\python.exe scripts/kaggle_set_b_audit.py` before staging or opening any pull request touching detector data or scripts.
