"""Pure, deterministic detector evaluation metrics.

No file I/O, no model loading, and no external side effects.
All boxes use pixel or normalized coordinates in (xMin, yMin, xMax, yMax) order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Any, Callable, Mapping, Sequence

FALSE_POSITIVE_BUCKETS = (
  "duplicate",
  "official_or_staff",
  "bench_or_crowd",
  "field_marking",
  "scorebug_or_graphic",
  "partial_player",
  "hallucination",
)

_OFFICIAL_LABELS = frozenset(
  {"ref", "referee", "official", "umpire", "judge", "linesman", "staff", "coach"}
)
_BENCH_CROWD_LABELS = frozenset(
  {"bench", "crowd", "spectator", "sideline", "non_player", "camera_crew", "mascot"}
)
_FIELD_MARKING_LABELS = frozenset(
  {"field_marking", "line", "yard_line", "hash", "logo", "number", "pylon"}
)
_SCOREBUG_LABELS = frozenset({"scorebug", "graphic", "overlay", "banner", "watermark"})
_UNKNOWN_TEAM_VALUES = frozenset({"", "unknown", "abstain", "none", "null"})


@dataclass
class MatchResult:
  """Result of matching predicted boxes to ground-truth boxes in one frame."""

  matched_pairs: list[dict[str, Any]] = field(default_factory=list)
  false_positives: list[dict[str, Any]] = field(default_factory=list)
  false_negatives: list[dict[str, Any]] = field(default_factory=list)


def _extract_box(item: Any) -> tuple[float, float, float, float]:
  """Extract (xMin, yMin, xMax, yMax) float tuple from a box sequence or mapping."""
  if isinstance(item, Mapping):
    raw = item.get("box", item.get("bbox"))
    if raw is None:
      raise ValueError("Mapping entry must contain 'box' or 'bbox'.")
  else:
    raw = item
  if len(raw) != 4:
    raise ValueError(f"Expected 4-element box (xMin, yMin, xMax, yMax), got length {len(raw)}.")
  return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))


def _extract_confidence(item: Any) -> float:
  if isinstance(item, Mapping):
    if "confidence" in item:
      return float(item["confidence"])
    if "score" in item:
      return float(item["score"])
  return 1.0


def _extract_label(item: Any) -> str:
  if isinstance(item, Mapping):
    val = item.get("class_name", item.get("label", item.get("category", "")))
    if val is not None:
      return str(val).strip().lower()
  return ""


def _extract_team(item: Any) -> str | None:
  if not isinstance(item, Mapping):
    return None
  for key in ("team_side", "team", "team_cluster", "cluster", "is_offense"):
    if key in item and item[key] is not None:
      val = item[key]
      if isinstance(val, bool):
        return "offense" if val else "defense"
      s = str(val).strip().lower()
      if s in _UNKNOWN_TEAM_VALUES:
        return None
      return s
  return None


def _box_center(box: Sequence[float]) -> tuple[float, float]:
  return ((float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5)


def _box_bottom_center(box: Sequence[float]) -> tuple[float, float]:
  return ((float(box[0]) + float(box[2])) * 0.5, float(box[3]))


def _box_height(box: Sequence[float]) -> float:
  return max(0.0, float(box[3]) - float(box[1]))


def _box_area(box: Sequence[float]) -> float:
  return max(0.0, float(box[2]) - float(box[0])) * max(0.0, float(box[3]) - float(box[1]))


def _euclidean(p1: tuple[float, float], p2: tuple[float, float]) -> float:
  return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _percentile(values: Sequence[float], q: float) -> float | None:
  """Deterministic linear-interpolation percentile matching numpy default."""
  if not values:
    return None
  ordered = sorted(float(v) for v in values)
  if len(ordered) == 1:
    return ordered[0]
  pos = (q / 100.0) * (len(ordered) - 1)
  low = int(math.floor(pos))
  high = int(math.ceil(pos))
  if low == high:
    return ordered[low]
  weight = pos - low
  return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _mean(values: Sequence[float]) -> float | None:
  if not values:
    return None
  return sum(values) / float(len(values))


def iou(a: Sequence[float], b: Sequence[float]) -> float:
  """Compute continuous Intersection-over-Union for two (xMin, yMin, xMax, yMax) boxes."""
  ax1, ay1, ax2, ay2 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
  bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])

  area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
  area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
  if area_a <= 0.0 or area_b <= 0.0:
    return 0.0

  ix1 = max(ax1, bx1)
  iy1 = max(ay1, by1)
  ix2 = min(ax2, bx2)
  iy2 = min(ay2, by2)
  inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
  if inter <= 0.0:
    return 0.0

  union = area_a + area_b - inter
  if union <= 0.0:
    return 0.0
  return inter / union


def match_frame(
  predictions: Sequence[Any],
  ground_truth: Sequence[Any],
  iou_threshold: float = 0.5,
) -> MatchResult:
  """Greedily match predictions to ground-truth boxes by confidence descending.

  An extra prediction that overlaps an already-matched GT at >= iou_threshold
  is recorded as a false positive with reason="duplicate".
  """
  pred_entries = [
    (idx, _extract_confidence(p), _extract_box(p), p)
    for idx, p in enumerate(predictions)
  ]
  pred_entries.sort(key=lambda item: (-item[1], item[0]))

  gt_boxes = [_extract_box(g) for g in ground_truth]
  matched_gt: set[int] = set()

  matched_pairs: list[dict[str, Any]] = []
  false_positives: list[dict[str, Any]] = []

  for pred_idx, conf, pbox, raw_pred in pred_entries:
    best_unmatched_gt = -1
    best_unmatched_iou = -1.0
    best_matched_gt = -1
    best_matched_iou = -1.0

    for gt_idx, gbox in enumerate(gt_boxes):
      score = iou(pbox, gbox)
      if gt_idx in matched_gt:
        if score > best_matched_iou:
          best_matched_iou = score
          best_matched_gt = gt_idx
      else:
        if score > best_unmatched_iou:
          best_unmatched_iou = score
          best_unmatched_gt = gt_idx

    if best_unmatched_gt >= 0 and best_unmatched_iou >= iou_threshold:
      matched_gt.add(best_unmatched_gt)
      matched_pairs.append(
        {
          "pred": raw_pred,
          "gt": ground_truth[best_unmatched_gt],
          "pred_idx": pred_idx,
          "gt_idx": best_unmatched_gt,
          "pred_box": pbox,
          "gt_box": gt_boxes[best_unmatched_gt],
          "iou": best_unmatched_iou,
          "confidence": conf,
        }
      )
    elif best_matched_gt >= 0 and best_matched_iou >= iou_threshold:
      false_positives.append(
        {
          "pred": raw_pred,
          "pred_idx": pred_idx,
          "pred_box": pbox,
          "confidence": conf,
          "reason": "duplicate",
          "duplicate_of_gt_idx": best_matched_gt,
          "max_iou": best_matched_iou,
        }
      )
    else:
      max_iou = max(best_unmatched_iou, best_matched_iou, 0.0)
      false_positives.append(
        {
          "pred": raw_pred,
          "pred_idx": pred_idx,
          "pred_box": pbox,
          "confidence": conf,
          "reason": "unmatched",
          "duplicate_of_gt_idx": None,
          "max_iou": max_iou,
        }
      )

  false_negatives = [
    {
      "gt": ground_truth[gt_idx],
      "gt_idx": gt_idx,
      "gt_box": gt_boxes[gt_idx],
    }
    for gt_idx in range(len(ground_truth))
    if gt_idx not in matched_gt
  ]

  return MatchResult(
    matched_pairs=matched_pairs,
    false_positives=false_positives,
    false_negatives=false_negatives,
  )


def average_precision(
  scored_detections: Sequence[Any],
  total_gt: int,
  iou_threshold: float = 0.5,
) -> float:
  """Compute Average Precision using COCO 101-point recall interpolation.

  Each entry in scored_detections may be:
    - (confidence, is_tp_bool)
    - (confidence, iou_float) where iou_float >= iou_threshold marks TP
    - dict with 'confidence'/'score' and one of 'is_tp', 'tp', or 'iou'
  """
  if total_gt <= 0 or not scored_detections:
    return 0.0

  parsed: list[tuple[float, bool, int]] = []
  for idx, item in enumerate(scored_detections):
    if isinstance(item, Mapping):
      conf = _extract_confidence(item)
      if "is_tp" in item:
        is_tp = bool(item["is_tp"])
      elif "tp" in item:
        is_tp = bool(item["tp"])
      elif "iou" in item:
        is_tp = float(item["iou"]) >= iou_threshold
      else:
        raise ValueError("scored_detections dict must include 'is_tp', 'tp', or 'iou'.")
    else:
      conf = float(item[0])
      flag = item[1]
      if isinstance(flag, bool):
        is_tp = flag
      else:
        is_tp = float(flag) >= iou_threshold
    parsed.append((conf, is_tp, idx))

  parsed.sort(key=lambda row: (-row[0], row[2]))

  precisions: list[float] = []
  recalls: list[float] = []
  cum_tp = 0
  cum_fp = 0
  for _, is_tp, _ in parsed:
    if is_tp:
      cum_tp += 1
    else:
      cum_fp += 1
    precisions.append(cum_tp / float(cum_tp + cum_fp))
    recalls.append(cum_tp / float(total_gt))

  # Monotonic precision envelope from right to left.
  envelope = list(precisions)
  for i in range(len(envelope) - 2, -1, -1):
    if envelope[i] < envelope[i + 1]:
      envelope[i] = envelope[i + 1]

  ap_sum = 0.0
  # Two-pointer scan over 101 recall thresholds [0.00, 0.01, ..., 1.00].
  j = 0
  n = len(recalls)
  for step in range(101):
    r_thresh = step / 100.0
    while j < n and recalls[j] < r_thresh:
      j += 1
    if j < n:
      ap_sum += envelope[j]

  return ap_sum / 101.0


def compute_center_inside_rate(
  body_preds: Sequence[Any],
  helmet_gts: Sequence[Any],
) -> dict[str, Any]:
  """Compute Track H diagnostic: fraction of GT helmet centers inside predicted body boxes."""
  pboxes = [_extract_box(p) for p in body_preds]
  gboxes = [_extract_box(g) for g in helmet_gts]
  total_gt = len(gboxes)
  total_preds = len(pboxes)

  if total_gt == 0:
    return {
      "inside_count": 0,
      "one_to_one_count": 0,
      "total_gt": 0,
      "total_preds": total_preds,
      "rate": 0.0,
      "one_to_one_rate": 0.0,
    }

  inside_count = 0
  candidates: list[tuple[float, int, int]] = []
  for gt_idx, gbox in enumerate(gboxes):
    cx, cy = _box_center(gbox)
    hit = False
    for pred_idx, pbox in enumerate(pboxes):
      if pbox[0] <= cx <= pbox[2] and pbox[1] <= cy <= pbox[3]:
        hit = True
        pcx, pcy = _box_center(pbox)
        dist = math.hypot(cx - pcx, cy - pcy)
        candidates.append((dist, gt_idx, pred_idx))
    if hit:
      inside_count += 1

  # One-to-one assignment prevents a single oversized box from inflating diagnostic coverage.
  candidates.sort(key=lambda row: (row[0], row[1], row[2]))
  used_gt: set[int] = set()
  used_pred: set[int] = set()
  for _, gt_idx, pred_idx in candidates:
    if gt_idx not in used_gt and pred_idx not in used_pred:
      used_gt.add(gt_idx)
      used_pred.add(pred_idx)

  one_to_one_count = len(used_gt)
  return {
    "inside_count": inside_count,
    "one_to_one_count": one_to_one_count,
    "total_gt": total_gt,
    "total_preds": total_preds,
    "rate": inside_count / float(total_gt),
    "one_to_one_rate": one_to_one_count / float(total_gt),
  }


def compute_detection_metrics(
  frames: Sequence[Mapping[str, Any]],
  iou_thresholds: Sequence[float] = (0.5,),
) -> dict[str, Any]:
  """Compute aggregate detection, AP/mAP, localization error, and Track H metrics."""
  thresholds = tuple(float(t) for t in iou_thresholds)
  if not thresholds:
    raise ValueError("iou_thresholds must be non-empty.")

  total_gt = 0
  total_preds = 0
  total_inside = 0
  total_one_to_one_inside = 0
  for frame in frames:
    preds = frame.get("predictions", [])
    gts = frame.get("ground_truth", [])
    total_gt += len(gts)
    total_preds += len(preds)
    ci = compute_center_inside_rate(preds, gts)
    total_inside += ci["inside_count"]
    total_one_to_one_inside += ci["one_to_one_count"]

  ap_by_threshold: dict[str, float] = {}
  precision_by_threshold: dict[str, float] = {}
  recall_by_threshold: dict[str, float] = {}
  threshold_stats: dict[float, dict[str, Any]] = {}

  for thr in thresholds:
    scored: list[tuple[float, bool]] = []
    tp = 0
    fp = 0
    fn = 0
    dup_fp = 0
    matched_ious: list[float] = []
    norm_center_errs: list[float] = []
    bottom_center_errs_px: list[float] = []
    center_errs_px: list[float] = []

    for frame in frames:
      res = match_frame(frame.get("predictions", []), frame.get("ground_truth", []), iou_threshold=thr)
      tp += len(res.matched_pairs)
      fp += len(res.false_positives)
      fn += len(res.false_negatives)
      for pair in res.matched_pairs:
        scored.append((pair["confidence"], True))
        matched_ious.append(pair["iou"])
        pbox = pair["pred_box"]
        gbox = pair["gt_box"]
        cerr = _euclidean(_box_center(pbox), _box_center(gbox))
        bcerr = _euclidean(_box_bottom_center(pbox), _box_bottom_center(gbox))
        gt_h = max(_box_height(gbox), 1e-9)
        center_errs_px.append(cerr)
        bottom_center_errs_px.append(bcerr)
        norm_center_errs.append(cerr / gt_h)
      for fp_entry in res.false_positives:
        scored.append((fp_entry["confidence"], False))
        if fp_entry["reason"] == "duplicate":
          dup_fp += 1

    ap = average_precision(scored, total_gt=total_gt, iou_threshold=thr)
    prec = (tp / float(tp + fp)) if (tp + fp) > 0 else 0.0
    rec = (tp / float(total_gt)) if total_gt > 0 else 0.0
    key = f"{thr:.2f}"
    ap_by_threshold[key] = ap
    precision_by_threshold[key] = prec
    recall_by_threshold[key] = rec
    threshold_stats[thr] = {
      "tp": tp,
      "fp": fp,
      "fn": fn,
      "duplicate_fp": dup_fp,
      "precision": prec,
      "recall": rec,
      "ap": ap,
      "matched_ious": matched_ious,
      "norm_center_errs": norm_center_errs,
      "bottom_center_errs_px": bottom_center_errs_px,
      "center_errs_px": center_errs_px,
    }

  # Primary reporting threshold: 0.50 if present, otherwise first threshold.
  primary_thr = next((t for t in thresholds if abs(t - 0.5) < 1e-9), thresholds[0])
  pstats = threshold_stats[primary_thr]
  prec = pstats["precision"]
  rec = pstats["recall"]
  f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

  map_50: float | None = None
  for t in thresholds:
    if abs(t - 0.5) < 1e-9:
      map_50 = threshold_stats[t]["ap"]
      break

  map_50_95: float | None = None
  if len(thresholds) > 1:
    map_50_95 = sum(threshold_stats[t]["ap"] for t in thresholds) / float(len(thresholds))

  n_frames = len(frames)
  fp_per_frame = (pstats["fp"] / float(n_frames)) if n_frames > 0 else 0.0
  dup_fp_rate = (pstats["duplicate_fp"] / float(pstats["fp"])) if pstats["fp"] > 0 else 0.0

  return {
    "n_frames": n_frames,
    "total_gt": total_gt,
    "total_preds": total_preds,
    "primary_iou_threshold": primary_thr,
    "total_tp": pstats["tp"],
    "total_fp": pstats["fp"],
    "total_fn": pstats["fn"],
    "duplicate_fp_count": pstats["duplicate_fp"],
    "duplicate_fp_rate": dup_fp_rate,
    "fp_per_frame": fp_per_frame,
    "precision": prec,
    "recall": rec,
    "f1": f1,
    "map_50": map_50,
    "map_50_95": map_50_95,
    "mean_iou": _mean(pstats["matched_ious"]),
    "center_error_norm_gt_h_median": _percentile(pstats["norm_center_errs"], 50.0),
    "center_error_norm_gt_h_p90": _percentile(pstats["norm_center_errs"], 90.0),
    "bottom_center_error_px_median": _percentile(pstats["bottom_center_errs_px"], 50.0),
    "bottom_center_error_px_p90": _percentile(pstats["bottom_center_errs_px"], 90.0),
    "center_error_px_median": _percentile(pstats["center_errs_px"], 50.0),
    "center_error_px_p90": _percentile(pstats["center_errs_px"], 90.0),
    "center_inside_body_box_rate": (total_inside / float(total_gt)) if total_gt > 0 else 0.0,
    "center_inside_one_to_one_rate": (
      total_one_to_one_inside / float(total_gt)
    ) if total_gt > 0 else 0.0,
    "ap_by_threshold": ap_by_threshold,
    "precision_by_threshold": precision_by_threshold,
    "recall_by_threshold": recall_by_threshold,
  }


def compute_count_metrics(
  frames: Sequence[Mapping[str, Any]],
  geometry_label: str = "player",
) -> dict[str, Any]:
  """Compute frame-level count integrity metrics.

  When geometry_label == "helmet", emits exact22_helmets_rate and
  exact22_helmets_matched_rate instead of shortened exact22_* keys.
  """
  n_frames = len(frames)
  errors: list[int] = []
  abs_errors: list[int] = []
  histogram: dict[str, int] = {}
  pred_count_histogram: dict[str, int] = {}

  eligible_count = 0
  exact22_hits = 0
  exact22_matched_hits = 0

  for frame in frames:
    preds = frame.get("predictions", [])
    gts = frame.get("ground_truth", [])
    pred_n = len(preds)
    gt_n = len(gts)
    diff = pred_n - gt_n

    errors.append(diff)
    abs_errors.append(abs(diff))
    dkey = str(diff)
    histogram[dkey] = histogram.get(dkey, 0) + 1
    pkey = str(pred_n)
    pred_count_histogram[pkey] = pred_count_histogram.get(pkey, 0) + 1

    explicit_eligible = frame.get("eligible")
    is_eligible = bool(explicit_eligible) if explicit_eligible is not None else (gt_n == 22)
    if is_eligible:
      eligible_count += 1
      if pred_n == 22:
        exact22_hits += 1
      res = match_frame(preds, gts, iou_threshold=0.5)
      if len(res.matched_pairs) >= 20:
        exact22_matched_hits += 1

  mae = (sum(abs_errors) / float(n_frames)) if n_frames > 0 else 0.0
  bias = (sum(errors) / float(n_frames)) if n_frames > 0 else 0.0

  under_rates: dict[str, float] = {}
  over_rates: dict[str, float] = {}
  within_rates: dict[str, float] = {}
  for tol in (0, 1, 2):
    if n_frames > 0:
      under_rates[str(tol)] = sum(1 for e in errors if e < -tol) / float(n_frames)
      over_rates[str(tol)] = sum(1 for e in errors if e > tol) / float(n_frames)
      within_rates[str(tol)] = sum(1 for e in abs_errors if e <= tol) / float(n_frames)
    else:
      under_rates[str(tol)] = 0.0
      over_rates[str(tol)] = 0.0
      within_rates[str(tol)] = 0.0

  exact_rate = (exact22_hits / float(eligible_count)) if eligible_count > 0 else None
  matched_rate = (exact22_matched_hits / float(eligible_count)) if eligible_count > 0 else None
  exact_ci = wilson_interval(exact22_hits, eligible_count) if eligible_count > 0 else None
  matched_ci = (
    wilson_interval(exact22_matched_hits, eligible_count) if eligible_count > 0 else None
  )

  sorted_hist = {str(k): histogram[str(k)] for k in sorted(int(x) for x in histogram)}
  sorted_pred_hist = {
    str(k): pred_count_histogram[str(k)] for k in sorted(int(x) for x in pred_count_histogram)
  }

  result: dict[str, Any] = {
    "geometry_label": geometry_label,
    "n_frames": n_frames,
    "eligible_count": eligible_count,
    "count_mae": mae,
    "count_bias": bias,
    "under_count_rates": under_rates,
    "over_count_rates": over_rates,
    "within_tol_rates": within_rates,
    "under_count_rate_tol0": under_rates["0"],
    "under_count_rate_tol1": under_rates["1"],
    "under_count_rate_tol2": under_rates["2"],
    "over_count_rate_tol0": over_rates["0"],
    "over_count_rate_tol1": over_rates["1"],
    "over_count_rate_tol2": over_rates["2"],
    "histogram": sorted_hist,
    "pred_count_histogram": sorted_pred_hist,
  }

  if geometry_label.strip().lower() == "helmet":
    result["exact22_helmets_rate"] = exact_rate
    result["exact22_helmets_matched_rate"] = matched_rate
    result["exact22_helmets_rate_wilson95"] = exact_ci
    result["exact22_helmets_matched_rate_wilson95"] = matched_ci
  else:
    result["exact22_rate"] = exact_rate
    result["exact22_matched_rate"] = matched_rate
    result["exact22_rate_wilson95"] = exact_ci
    result["exact22_matched_rate_wilson95"] = matched_ci

  return result


def compute_small_box_metrics(
  frames: Sequence[Mapping[str, Any]],
  height_cuts: Sequence[float] = (64, 96),
) -> dict[str, Any]:
  """Compute recall stratified by GT box height buckets and vertical image thirds."""
  cuts = sorted(float(c) for c in set(height_cuts))
  if not cuts:
    raise ValueError("height_cuts must be non-empty.")

  def _fmt(val: float) -> str:
    return str(int(val)) if val == int(val) else f"{val:g}"

  bucket_names: list[str] = [f"lt_{_fmt(cuts[0])}"]
  for i in range(len(cuts) - 1):
    bucket_names.append(f"{_fmt(cuts[i])}_to_{_fmt(cuts[i + 1])}")
  bucket_names.append(f"ge_{_fmt(cuts[-1])}")

  by_height_counts: dict[str, list[int]] = {name: [0, 0] for name in bucket_names}
  cum_below_counts: dict[str, list[int]] = {f"lt_{_fmt(c)}": [0, 0] for c in cuts}
  thirds_counts: dict[str, list[int]] = {
    "top": [0, 0],
    "middle": [0, 0],
    "bottom": [0, 0],
  }

  for frame in frames:
    preds = frame.get("predictions", [])
    gts = frame.get("ground_truth", [])
    res = match_frame(preds, gts, iou_threshold=0.5)
    matched_gt_indices = {pair["gt_idx"] for pair in res.matched_pairs}

    frame_h = frame.get("height", frame.get("image_height"))
    if frame_h is None or float(frame_h) <= 0.0:
      max_y = 0.0
      for item in gts:
        max_y = max(max_y, _extract_box(item)[3])
      for item in preds:
        max_y = max(max_y, _extract_box(item)[3])
      frame_h = max_y if max_y > 0.0 else 1.0
    else:
      frame_h = float(frame_h)

    for gt_idx, gt in enumerate(gts):
      gbox = _extract_box(gt)
      h = _box_height(gbox)
      is_tp = 1 if gt_idx in matched_gt_indices else 0

      if h < cuts[0]:
        bname = bucket_names[0]
      elif h >= cuts[-1]:
        bname = bucket_names[-1]
      else:
        bname = bucket_names[-1]
        for i in range(len(cuts) - 1):
          if cuts[i] <= h < cuts[i + 1]:
            bname = bucket_names[i + 1]
            break
      by_height_counts[bname][0] += 1
      by_height_counts[bname][1] += is_tp

      for c in cuts:
        if h < c:
          ckey = f"lt_{_fmt(c)}"
          cum_below_counts[ckey][0] += 1
          cum_below_counts[ckey][1] += is_tp

      _, cy = _box_center(gbox)
      cy_norm = cy / frame_h
      if cy_norm < (1.0 / 3.0):
        tname = "top"
      elif cy_norm < (2.0 / 3.0):
        tname = "middle"
      else:
        tname = "bottom"
      thirds_counts[tname][0] += 1
      thirds_counts[tname][1] += is_tp

  def _finalize(raw: dict[str, list[int]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, (gt_n, tp_n) in raw.items():
      out[key] = {
        "gt_count": gt_n,
        "tp": tp_n,
        "fn": gt_n - tp_n,
        "recall": (tp_n / float(gt_n)) if gt_n > 0 else None,
      }
    return out

  return {
    "height_cuts": list(cuts),
    "by_height": _finalize(by_height_counts),
    "cumulative_below_cut": _finalize(cum_below_counts),
    "vertical_thirds": _finalize(thirds_counts),
  }


def _overlaps_any(box: Sequence[float], zones: Sequence[Any], threshold: float) -> bool:
  for zone in zones:
    if iou(box, _extract_box(zone)) >= threshold:
      return True
  return False


def classify_false_positive(
  prediction: Any,
  frame: Mapping[str, Any],
) -> str:
  """Deterministically classify a false-positive prediction into one of 7 buckets.

  Buckets: duplicate, official_or_staff, bench_or_crowd, field_marking,
  scorebug_or_graphic, partial_player, hallucination.
  """
  pbox = _extract_box(prediction)
  plabel = _extract_label(prediction)
  pred_map = prediction if isinstance(prediction, Mapping) else {}

  # 1. duplicate
  if pred_map.get("reason") == "duplicate" or bool(pred_map.get("is_duplicate")):
    return "duplicate"
  matched_gt_boxes = frame.get("matched_gt_boxes", [])
  if matched_gt_boxes and _overlaps_any(pbox, matched_gt_boxes, 0.5):
    return "duplicate"
  gts = frame.get("ground_truth", [])
  if "predictions" in frame and gts:
    pconf = _extract_confidence(prediction)
    for g in gts:
      gbox = _extract_box(g)
      if iou(pbox, gbox) >= 0.5:
        for other in frame["predictions"]:
          if other is prediction:
            continue
          oconf = _extract_confidence(other)
          obox = _extract_box(other)
          if oconf > pconf and iou(obox, gbox) >= 0.5:
            return "duplicate"

  # 2. official_or_staff
  if plabel in _OFFICIAL_LABELS or bool(pred_map.get("is_official_or_staff")):
    return "official_or_staff"
  official_zones = list(frame.get("official_boxes", [])) + list(frame.get("staff_boxes", []))
  for g in gts:
    if _extract_label(g) in _OFFICIAL_LABELS:
      official_zones.append(g)
  if official_zones and _overlaps_any(pbox, official_zones, 0.3):
    return "official_or_staff"

  # 3. scorebug_or_graphic
  if plabel in _SCOREBUG_LABELS or bool(pred_map.get("in_scorebug")):
    return "scorebug_or_graphic"
  graphic_zones = list(frame.get("scorebug_boxes", [])) + list(frame.get("graphic_boxes", []))
  if graphic_zones and _overlaps_any(pbox, graphic_zones, 0.3):
    return "scorebug_or_graphic"
  bottom_frac = frame.get("bottom_graphic_frac")
  frame_h = frame.get("height", frame.get("image_height"))
  if bottom_frac is not None and frame_h is not None and float(frame_h) > 0.0:
    _, cy = _box_center(pbox)
    if cy >= float(frame_h) * (1.0 - float(bottom_frac)):
      return "scorebug_or_graphic"

  # 4. bench_or_crowd
  if (
    plabel in _BENCH_CROWD_LABELS
    or bool(pred_map.get("in_bench_or_crowd"))
    or pred_map.get("on_field") is False
  ):
    return "bench_or_crowd"
  bench_zones = (
    list(frame.get("bench_boxes", []))
    + list(frame.get("crowd_boxes", []))
    + list(frame.get("sideline_boxes", []))
  )
  if bench_zones and _overlaps_any(pbox, bench_zones, 0.3):
    return "bench_or_crowd"
  field_bounds = frame.get("field_bounds")
  if field_bounds is not None and len(field_bounds) == 4:
    cx, cy = _box_center(pbox)
    fx1, fy1, fx2, fy2 = (float(v) for v in field_bounds)
    if not (fx1 <= cx <= fx2 and fy1 <= cy <= fy2):
      return "bench_or_crowd"

  # 5. field_marking
  if plabel in _FIELD_MARKING_LABELS or bool(pred_map.get("is_field_marking")):
    return "field_marking"
  marking_zones = list(frame.get("field_marking_boxes", []))
  if marking_zones and _overlaps_any(pbox, marking_zones, 0.25):
    return "field_marking"

  # 6. partial_player
  max_gt_iou = 0.0
  for g in gts:
    score = iou(pbox, _extract_box(g))
    if score > max_gt_iou:
      max_gt_iou = score
  if 0.1 <= max_gt_iou < 0.5:
    return "partial_player"

  # 7. hallucination
  return "hallucination"


def compute_team_metrics(frames: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
  """Compute team assignment metrics with per-frame majority-vote cluster alignment.

  Returns status="not_measurable" with a clear reason when GT team labels are missing.
  """
  has_any_team_gt = False
  for frame in frames:
    for gt in frame.get("ground_truth", []):
      if _extract_team(gt) is not None:
        has_any_team_gt = True
        break
    if has_any_team_gt:
      break

  if not has_any_team_gt:
    return {
      "status": "not_measurable",
      "reason": "Ground-truth team labels are missing for all frames.",
      "frames_evaluated": 0,
      "total_frames": len(frames),
    }

  total_evaluated = 0
  total_correct = 0
  total_abstained = 0
  lopsided_failures = 0
  frames_evaluated = 0
  per_frame_accuracy: list[float] = []

  for frame in frames:
    gts = frame.get("ground_truth", [])
    preds = frame.get("predictions", [])
    res = match_frame(preds, gts, iou_threshold=0.5)

    labeled_pairs: list[tuple[str, str | None]] = []
    for pair in res.matched_pairs:
      gt_team = _extract_team(pair["gt"])
      if gt_team is None:
        continue
      pred_team = _extract_team(pair["pred"])
      labeled_pairs.append((gt_team, pred_team))

    if not labeled_pairs:
      continue

    frames_evaluated += 1
    non_abstain = [(g, p) for g, p in labeled_pairs if p is not None]
    abstained = len(labeled_pairs) - len(non_abstain)
    total_abstained += abstained

    if not non_abstain:
      continue

    # Majority-vote mapping from predicted cluster label to GT team label within frame.
    vote_table: dict[str, dict[str, int]] = {}
    pred_counts: dict[str, int] = {}
    for g, p in non_abstain:
      assert p is not None
      bucket = vote_table.setdefault(p, {})
      bucket[g] = bucket.get(g, 0) + 1
      pred_counts[p] = pred_counts.get(p, 0) + 1

    # Choose optimal 1-to-1 alignment when there are 2 pred clusters and 2 GT teams.
    pred_labels = sorted(vote_table.keys())
    gt_labels = sorted({g for g, _ in non_abstain})
    if len(pred_labels) == 2 and len(gt_labels) == 2:
      p0, p1 = pred_labels
      g0, g1 = gt_labels
      direct = vote_table[p0].get(g0, 0) + vote_table[p1].get(g1, 0)
      swapped = vote_table[p0].get(g1, 0) + vote_table[p1].get(g0, 0)
      frame_correct = max(direct, swapped)
    else:
      frame_correct = sum(max(counts.values()) for counts in vote_table.values())

    frame_n = len(non_abstain)
    total_evaluated += frame_n
    total_correct += frame_correct
    per_frame_accuracy.append(frame_correct / float(frame_n))

    if len(pred_counts) == 2:
      counts = list(pred_counts.values())
      if abs(counts[0] - counts[1]) > 4:
        lopsided_failures += 1

  total_pairs = total_evaluated + total_abstained
  if total_pairs == 0:
    return {
      "status": "not_measurable",
      "reason": "No matched boxes had ground-truth team labels.",
      "frames_evaluated": 0,
      "total_frames": len(frames),
    }

  return {
    "status": "ok",
    "frames_evaluated": frames_evaluated,
    "total_frames": len(frames),
    "total_evaluated": total_evaluated,
    "correct": total_correct,
    "accuracy": (total_correct / float(total_evaluated)) if total_evaluated > 0 else None,
    "abstention_count": total_abstained,
    "abstention_rate": total_abstained / float(total_pairs),
    "lopsided_failure_count": lopsided_failures,
    "lopsided_failure_rate": (
      lopsided_failures / float(frames_evaluated) if frames_evaluated > 0 else 0.0
    ),
    "per_frame_accuracy": per_frame_accuracy,
  }


def wilson_interval(
  successes: int,
  n: int,
  z: float = 1.959964,
) -> tuple[float, float]:
  """Compute the Wilson score confidence interval for a binomial proportion."""
  if n < 0:
    raise ValueError("n must be non-negative.")
  if successes < 0 or successes > n:
    raise ValueError(f"successes ({successes}) must be within [0, n ({n})].")
  if n == 0:
    return (0.0, 0.0)

  p = successes / float(n)
  z2 = z * z
  denom = 1.0 + z2 / float(n)
  center = (p + z2 / (2.0 * float(n))) / denom
  radicand = (p * (1.0 - p) / float(n)) + (z2 / (4.0 * float(n) * float(n)))
  half = (z / denom) * math.sqrt(max(0.0, radicand))
  low = max(0.0, center - half)
  high = min(1.0, center + half)
  return (low, high)


def _group_frames(frames: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
  groups: dict[str, list[Mapping[str, Any]]] = {}
  for idx, frame in enumerate(frames):
    raw_gid = (
      frame.get("group_id")
      or frame.get("game_id")
      or frame.get("game_key")
      or frame.get("frame_id")
    )
    gid = str(raw_gid) if raw_gid is not None else f"frame_{idx}"
    groups.setdefault(gid, []).append(frame)
  return groups


def paired_group_bootstrap(
  frames_a: Sequence[Mapping[str, Any]],
  frames_b: Sequence[Mapping[str, Any]],
  metric_fn: Callable[[Sequence[Mapping[str, Any]]], float],
  resamples: int = 2000,
  seed: int = 20270102,
) -> dict[str, Any]:
  """Paired cluster bootstrap comparing metric_fn(frames_a) - metric_fn(frames_b)."""
  if resamples <= 0:
    raise ValueError("resamples must be positive.")

  groups_a = _group_frames(frames_a)
  groups_b = _group_frames(frames_b)
  keys_a = sorted(groups_a.keys())
  keys_b = sorted(groups_b.keys())
  if keys_a != keys_b:
    raise ValueError("frames_a and frames_b must share identical group IDs for paired bootstrap.")
  if not keys_a:
    raise ValueError("Cannot run paired_group_bootstrap on empty frame sequences.")

  obs_a = float(metric_fn(frames_a))
  obs_b = float(metric_fn(frames_b))
  obs_diff = obs_a - obs_b

  rng = random.Random(seed)
  n_groups = len(keys_a)
  diffs: list[float] = []
  for _ in range(resamples):
    sampled_keys = rng.choices(keys_a, k=n_groups)
    boot_a: list[Mapping[str, Any]] = []
    boot_b: list[Mapping[str, Any]] = []
    for k in sampled_keys:
      boot_a.extend(groups_a[k])
      boot_b.extend(groups_b[k])
    diffs.append(float(metric_fn(boot_a)) - float(metric_fn(boot_b)))

  mean_diff = sum(diffs) / float(len(diffs))
  var = sum((d - mean_diff) ** 2 for d in diffs) / float(len(diffs))
  std_diff = math.sqrt(var)
  ci_low = float(_percentile(diffs, 2.5) or 0.0)
  ci_high = float(_percentile(diffs, 97.5) or 0.0)
  frac_le_zero = sum(1 for d in diffs if d <= 0.0) / float(len(diffs))
  frac_ge_zero = sum(1 for d in diffs if d >= 0.0) / float(len(diffs))
  p_value = min(1.0, 2.0 * min(frac_le_zero, frac_ge_zero))

  return {
    "metric_a": obs_a,
    "metric_b": obs_b,
    "observed_diff": obs_diff,
    "mean_diff": mean_diff,
    "std_diff": std_diff,
    "ci_low": ci_low,
    "ci_high": ci_high,
    "p_value": p_value,
    "n_groups": n_groups,
    "resamples": resamples,
    "seed": seed,
  }
