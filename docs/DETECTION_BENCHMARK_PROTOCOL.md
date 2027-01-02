# Detection Benchmark Protocol

> **Status:** *Planned benchmark protocol — acceptance gates below are targets, not current claims.*  
> No metric threshold in this document should be cited as achieved performance unless backed by a reproducible evaluation run artifact on the gold broadcast split.

---

## 1. Gold Broadcast Annotation Schema

All detection, tracking, and team-classification ablations must be evaluated against a versioned, game-grouped gold dataset.

### 1.1 Format & Taxonomy
- **Annotation format:** `COCO JSON` (`images`, `annotations`, `categories`, `licenses`, plus custom play-level metadata: `game_id`, `play_id`, `frame_idx`, `camera_angle`, `snap_offset_sec`).
- **Required classes (3):**
  1. `player` — uniformed offensive or defensive players on the field.
  2. `official` — referees / line judges (excluded from 22-player counts).
  3. `non_player` — coaches, sidelines personnel, camera crew, ball boys, mascots.
- **Additional attributes (per `player` box, when annotated):**
  - `team_side`: `offense` | `defense` | `unknown`
  - `occluded`: boolean flag for crowded trench / overlapping bodies
  - `truncated`: boolean flag for players clipped at frame border or broadcast graphic overlay
  - `in_endzone_or_sideline`: boolean

### 1.2 Split Discipline
- **Game-level splits only:** Split `train` / `val` / `test` strictly by `game_id` (no frames or plays from the same game shared across splits) to prevent jersey-color, stadium, lighting, and broadcast-overlay leakage.
- Suggested starting split: `70%` train / `15%` val / `15%` test by game count, stratified across daylight vs. night games and camera angles (All-22 vs. wide broadcast).

### 1.3 Provenance & Rights Manifest (`rights.csv`)
Every clip or still frame added to the benchmark must have a row in `rights.csv`:

```text
clip_id,game_id,source_url_or_archive,owner,license_or_usage_basis,redistribution_allowed,notes,added_date
```

Clips without a verified entry in `rights.csv` are excluded from reproducible benchmark runs and public exports.

---

## 2. Ablation Matrix

Run each experiment on identical game-level `val` / `test` splits with fixed seeds and logged config hashes.

| ID | Component Under Test | Configuration | Primary Question Answered |
| --- | --- | --- | --- |
| **A0** | Gridiron baseline | Current `models/gridiron_yolov8.pt` single-pass detector + standard NMS | Baseline recall/precision, count error, and latency |
| **A1** | SAHI sliced inference | Tile sizes `640` and `512` (overlapping slices merged back to full frame) | Does slicing recover small/far-field safeties and boundary players? |
| **A2** | Box fusion | Weighted Boxes Fusion (WBF) and Soft-NMS vs. standard greedy NMS | Does fusion improve occluded trench recall without inflating duplicates? |
| **B** | Detector architecture & license | **RF-DETR Nano / Small** (permissive license) vs. **YOLOv8 / YOLO11s** | Accuracy-per-ms and licensing trade-off on gold broadcast frames |
| **C** | Multi-frame tracking | **ByteTrack** vs. **BoT-SORT** (for video / multi-frame clips) | Do temporal IDs reduce frame-to-frame flicker and false-positive pops? |
| **D** | Team / role assignment | Full-**Lab** color features + **DINOv2-Small** embeddings with tracklet majority vote + explicit **unknown margin** | Does combining appearance + temporal voting cut offense/defense flips and abstain cleanly on ambiguous players? |
| **E** | Pose / ground-contact anchor | **RTMPose** keypoints for feet / stance estimation | Do ankle/foot anchors reduce homography projection error compared to box bottom-center? |

---

## 3. Reporting Metrics

Report both overall and stratified metrics (All-22 vs. wide broadcast; trench-occluded vs. open-field; daylight vs. prime-time/turf glare):

- **Detection:** `mAP@50`, `mAP@50:95`, per-class precision/recall (`player`, `official`, `non_player`), official-as-player false positive rate.
- **Play-level counting:** Exact 22-player rate, MAE of detected player count, fraction of plays passing `18–24` player acceptance gate.
- **Team assignment:** Per-player offense/defense accuracy (excluding abstentions), abstention rate at chosen unknown margin, lopsided-team failure rate (`|N_off - N_def| > 4`).
- **Projection / geometry (when calibration is available):** Median and P90 ground-point error (yards) comparing box bottom-center vs. RTMPose foot anchor.
- **Runtime:** End-to-end latency (ms/frame on target CPU/GPU) and peak VRAM.

---

## 4. Acceptance Gates (*Targets, Not Current Claims*)

The following gates are **future release targets** for graduating a candidate pipeline from experimental ablation to default config — they are **not** claims about current system accuracy:

- **Player detection recall:** *Target:* `>= 0.96` on unoccluded on-field `player` boxes; `>= 0.90` overall including occluded trench boxes.
- **Official / non-player rejection:** *Target:* `<= 0.02` false-positive rate of `official` or `non_player` promoted to active `player`.
- **Player count integrity:** *Target:* `>= 0.90` of valid broadcast pre-snap frames within `20–24` detected players; MAE `<= 1.0` player/frame.
- **Team assignment (post-abstention):** *Target:* `>= 0.95` offense/defense accuracy on non-abstained players, with abstention rate `<= 0.10` and `<= 0.03` lopsided-count failures.
- **Reproducibility:** *Target:* Complete `rights.csv` coverage, committed game-level split manifest, config hash, and pinned weights checksum for every promoted model.
