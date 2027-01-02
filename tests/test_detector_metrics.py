"""Unit tests for pure detector evaluation metrics (src/detector/metrics.py)."""

import math
import pytest

from src.detector.metrics import (
  FALSE_POSITIVE_BUCKETS,
  average_precision,
  classify_false_positive,
  compute_center_inside_rate,
  compute_count_metrics,
  compute_detection_metrics,
  compute_small_box_metrics,
  compute_team_metrics,
  iou,
  match_frame,
  paired_group_bootstrap,
  wilson_interval,
)


def _box_list(count, start_x=0.0, y1=10.0, w=20.0, h=30.0, step=30.0):
  return [
    {"box": [start_x + i * step, y1, start_x + i * step + w, y1 + h], "confidence": 0.9}
    for i in range(count)
  ]


def test_iou_exact_partial_disjoint_and_degenerate():
  assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
  assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50.0 / 150.0)
  assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == pytest.approx(0.0)
  assert iou([5, 5, 5, 10], [0, 0, 10, 10]) == pytest.approx(0.0)
  assert iou([10, 10, 0, 0], [0, 0, 10, 10]) == pytest.approx(0.0)


def test_match_frame_greedy_confidence_order():
  gt = [{"box": [0, 0, 10, 10]}, {"box": [12, 0, 22, 10]}]
  preds = [
    {"box": [1, 0, 11, 10], "confidence": 0.6},
    {"box": [0, 0, 10, 10], "confidence": 0.95},
  ]
  res = match_frame(preds, gt, iou_threshold=0.5)
  assert len(res.matched_pairs) == 1
  assert res.matched_pairs[0]["confidence"] == pytest.approx(0.95)
  assert res.matched_pairs[0]["gt_idx"] == 0
  assert len(res.false_positives) == 1
  assert res.false_positives[0]["reason"] == "duplicate"
  assert len(res.false_negatives) == 1
  assert res.false_negatives[0]["gt_idx"] == 1


def test_match_frame_duplicate_detection_is_fp():
  gt = [{"box": [10, 10, 30, 50]}]
  preds = [
    {"box": [10, 10, 30, 50], "confidence": 0.9},
    {"box": [11, 10, 31, 50], "confidence": 0.8},
    {"box": [100, 100, 120, 140], "confidence": 0.7},
  ]
  res = match_frame(preds, gt, iou_threshold=0.5)
  assert len(res.matched_pairs) == 1
  assert len(res.false_positives) == 2
  reasons = [fp["reason"] for fp in res.false_positives]
  assert reasons == ["duplicate", "unmatched"]
  assert res.false_positives[0]["duplicate_of_gt_idx"] == 0
  assert res.false_negatives == []


def test_match_frame_empty_predictions_and_empty_gt():
  gt = [{"box": [0, 0, 10, 10]}]
  res_no_pred = match_frame([], gt)
  assert res_no_pred.matched_pairs == []
  assert res_no_pred.false_positives == []
  assert len(res_no_pred.false_negatives) == 1

  preds = [{"box": [0, 0, 10, 10], "confidence": 0.5}]
  res_no_gt = match_frame(preds, [])
  assert res_no_gt.matched_pairs == []
  assert len(res_no_gt.false_positives) == 1
  assert res_no_gt.false_positives[0]["reason"] == "unmatched"
  assert res_no_gt.false_negatives == []


def test_average_precision_coco_101_perfect_and_partial():
  perfect = [(0.9, True), (0.8, True)]
  assert average_precision(perfect, total_gt=2) == pytest.approx(1.0)

  # 1 TP (0.9) then 1 FP (0.8) out of 2 GT: recall hits 0.5 with precision 1.0 -> 51/101.
  half_clean = [(0.9, True), (0.8, False)]
  assert average_precision(half_clean, total_gt=2) == pytest.approx(51.0 / 101.0)

  # 1 FP (0.9) then 1 TP (0.8) out of 2 GT: recall hits 0.5 with precision 0.5 -> 25.5/101.
  half_noisy = [(0.9, False), (0.8, True)]
  assert average_precision(half_noisy, total_gt=2) == pytest.approx(25.5 / 101.0)

  # Float IoU entries also supported with threshold check.
  iou_entries = [{"score": 0.9, "iou": 0.75}, {"score": 0.7, "iou": 0.30}]
  assert average_precision(iou_entries, total_gt=2, iou_threshold=0.5) == pytest.approx(51.0 / 101.0)


def test_average_precision_zero_gt_returns_zero():
  assert average_precision([], total_gt=0) == 0.0
  assert average_precision([(0.9, False)], total_gt=0) == 0.0
  assert average_precision([], total_gt=5) == 0.0


def test_compute_detection_metrics_precision_recall_map_and_errors():
  frame = {
    "predictions": [
      {"box": [0, 0, 20, 40], "confidence": 0.95},
      {"box": [52, 0, 72, 40], "confidence": 0.85},  # shifted +2 px in x
      {"box": [1, 0, 21, 40], "confidence": 0.70},   # duplicate on GT 0
    ],
    "ground_truth": [
      {"box": [0, 0, 20, 40]},
      {"box": [50, 0, 70, 40]},
      {"box": [200, 200, 220, 240]},  # FN
    ],
  }
  out = compute_detection_metrics([frame], iou_thresholds=(0.5,))
  assert out["total_gt"] == 3
  assert out["total_tp"] == 2
  assert out["total_fp"] == 1
  assert out["total_fn"] == 1
  assert out["duplicate_fp_count"] == 1
  assert out["precision"] == pytest.approx(2.0 / 3.0)
  assert out["recall"] == pytest.approx(2.0 / 3.0)
  assert out["f1"] == pytest.approx(2.0 / 3.0)
  assert out["map_50"] is not None
  assert out["map_50_95"] is None
  assert out["mean_iou"] > 0.8
  assert out["center_error_px_median"] == pytest.approx(1.0)
  assert out["bottom_center_error_px_median"] == pytest.approx(1.0)
  assert out["center_error_norm_gt_h_median"] == pytest.approx(1.0 / 40.0)


def test_compute_detection_metrics_map_50_95_range():
  # Slightly shifted prediction passes IoU 0.50 (iou=18/22~0.818) but fails 0.85+.
  frame = {
    "predictions": [{"box": [2, 0, 22, 40], "confidence": 0.9}],
    "ground_truth": [{"box": [0, 0, 20, 40]}],
  }
  thresholds = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
  out = compute_detection_metrics([frame], iou_thresholds=thresholds)
  assert out["map_50"] == pytest.approx(1.0)
  # Passes 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80 -> 7 of 10 thresholds.
  assert out["map_50_95"] == pytest.approx(0.7)


def test_compute_center_inside_rate_track_h():
  body_preds = [
    {"box": [10, 10, 50, 120]},
    {"box": [100, 20, 140, 130]},
  ]
  helmet_gts = [
    {"box": [22, 14, 38, 30]},   # center (30, 22) inside body 0
    {"box": [24, 35, 40, 51]},   # center (32, 43) also inside body 0
    {"box": [200, 200, 216, 216]},  # outside all bodies
  ]
  ci = compute_center_inside_rate(body_preds, helmet_gts)
  assert ci["total_gt"] == 3
  assert ci["inside_count"] == 2
  assert ci["rate"] == pytest.approx(2.0 / 3.0)
  assert ci["one_to_one_count"] == 1
  assert ci["one_to_one_rate"] == pytest.approx(1.0 / 3.0)


def test_compute_count_metrics_player_exact22_and_matched():
  gt22 = _box_list(22)
  # Frame 0: exact 22 and all 22 matched.
  f0 = {"predictions": list(gt22), "ground_truth": list(gt22)}
  # Frame 1: 22 preds, but 3 are shifted away -> exact count hit, 19 matched (misses >= 20).
  p1 = list(gt22[:19]) + _box_list(3, start_x=2000.0)
  f1 = {"predictions": p1, "ground_truth": list(gt22)}
  # Frame 2: only 10 GT -> ineligible for exact-22 rate.
  f2 = {"predictions": _box_list(12), "ground_truth": _box_list(10)}

  out = compute_count_metrics([f0, f1, f2], geometry_label="player")
  assert "exact22_rate" in out
  assert "exact22_matched_rate" in out
  assert "exact22_helmets_rate" not in out
  assert out["eligible_count"] == 2
  assert out["exact22_rate"] == pytest.approx(1.0)
  assert out["exact22_matched_rate"] == pytest.approx(0.5)
  assert out["count_mae"] == pytest.approx(2.0 / 3.0)
  assert out["count_bias"] == pytest.approx(2.0 / 3.0)
  assert out["over_count_rate_tol0"] == pytest.approx(1.0 / 3.0)
  assert out["over_count_rate_tol1"] == pytest.approx(1.0 / 3.0)
  assert out["over_count_rate_tol2"] == pytest.approx(0.0)
  assert out["histogram"] == {"0": 2, "2": 1}


def test_compute_count_metrics_helmet_geometry_labels():
  gt22 = _box_list(22)
  f0 = {"predictions": list(gt22), "ground_truth": list(gt22)}
  out = compute_count_metrics([f0], geometry_label="helmet")
  assert out["geometry_label"] == "helmet"
  assert "exact22_helmets_rate" in out
  assert "exact22_helmets_matched_rate" in out
  assert "exact22_rate" not in out
  assert "exact22_matched_rate" not in out
  assert out["exact22_helmets_rate"] == pytest.approx(1.0)
  assert out["exact22_helmets_matched_rate"] == pytest.approx(1.0)


def test_compute_small_box_metrics_height_cuts_and_vertical_thirds():
  frame = {
    "height": 300,
    "ground_truth": [
      {"box": [10, 10, 30, 50]},     # h=40 (<64), cy=30 (top)
      {"box": [50, 110, 80, 190]},   # h=80 (64-96), cy=150 (middle)
      {"box": [100, 180, 140, 290]}, # h=110 (>=96), cy=235 (bottom)
    ],
    "predictions": [
      {"box": [10, 10, 30, 50], "confidence": 0.9},     # matches top small
      {"box": [100, 180, 140, 290], "confidence": 0.9}, # matches bottom large
    ],
  }
  out = compute_small_box_metrics([frame], height_cuts=(64, 96))
  assert out["by_height"]["lt_64"]["recall"] == pytest.approx(1.0)
  assert out["by_height"]["64_to_96"]["recall"] == pytest.approx(0.0)
  assert out["by_height"]["ge_96"]["recall"] == pytest.approx(1.0)
  assert out["cumulative_below_cut"]["lt_96"]["recall"] == pytest.approx(0.5)
  assert out["vertical_thirds"]["top"]["recall"] == pytest.approx(1.0)
  assert out["vertical_thirds"]["middle"]["recall"] == pytest.approx(0.0)
  assert out["vertical_thirds"]["bottom"]["recall"] == pytest.approx(1.0)


def test_classify_false_positive_all_seven_buckets():
  base_frame = {
    "height": 1000,
    "ground_truth": [{"box": [100, 100, 140, 180]}],
    "matched_gt_boxes": [[100, 100, 140, 180]],
    "official_boxes": [[200, 200, 240, 280]],
    "scorebug_boxes": [[10, 900, 300, 980]],
    "bench_boxes": [[400, 20, 600, 80]],
    "field_marking_boxes": [[500, 500, 560, 520]],
  }
  cases = [
    ({"box": [101, 100, 141, 180]}, "duplicate"),
    ({"box": [202, 200, 242, 280]}, "official_or_staff"),
    ({"box": [15, 905, 295, 975]}, "scorebug_or_graphic"),
    ({"box": [410, 20, 590, 80]}, "bench_or_crowd"),
    ({"box": [500, 500, 560, 520]}, "field_marking"),
    ({"box": [125, 100, 165, 180]}, "partial_player"),
    ({"box": [800, 400, 840, 480]}, "hallucination"),
  ]
  seen = set()
  for pred, expected in cases:
    bucket = classify_false_positive(pred, base_frame)
    assert bucket == expected
    seen.add(bucket)
  assert seen == set(FALSE_POSITIVE_BUCKETS)


def test_compute_team_metrics_missing_gt_and_cluster_alignment():
  no_team_frames = [{"predictions": _box_list(2), "ground_truth": _box_list(2)}]
  missing_res = compute_team_metrics(no_team_frames)
  assert missing_res["status"] == "not_measurable"
  assert "reason" in missing_res

  # Predicted cluster labels are flipped relative to GT offense/defense.
  gt = [
    {"box": [0, 0, 20, 40], "team_side": "offense"},
    {"box": [30, 0, 50, 40], "team_side": "offense"},
    {"box": [60, 0, 80, 40], "team_side": "defense"},
    {"box": [90, 0, 110, 40], "team_side": "defense"},
  ]
  pred = [
    {"box": [0, 0, 20, 40], "confidence": 0.9, "team_cluster": "cluster_b"},
    {"box": [30, 0, 50, 40], "confidence": 0.9, "team_cluster": "cluster_b"},
    {"box": [60, 0, 80, 40], "confidence": 0.9, "team_cluster": "cluster_a"},
    {"box": [90, 0, 110, 40], "confidence": 0.9, "team_cluster": "cluster_a"},
  ]
  aligned = compute_team_metrics([{"predictions": pred, "ground_truth": gt}])
  assert aligned["status"] == "ok"
  assert aligned["accuracy"] == pytest.approx(1.0)
  assert aligned["abstention_count"] == 0
  assert aligned["lopsided_failure_count"] == 0


def test_wilson_interval_and_paired_group_bootstrap_deterministic():
  low, high = wilson_interval(0, 10)
  assert low == pytest.approx(0.0)
  assert 0.25 < high < 0.35

  low_half, high_half = wilson_interval(50, 100)
  assert low_half < 0.5 < high_half
  assert math.isclose(low_half + high_half, 1.0, abs_tol=1e-6)
  assert wilson_interval(0, 0) == (0.0, 0.0)

  with pytest.raises(ValueError):
    wilson_interval(5, 3)

  frames_a = [
    {"group_id": f"g{i}", "score": 1.0 if i < 4 else 0.5}
    for i in range(6)
  ]
  frames_b = [
    {"group_id": f"g{i}", "score": 0.0 if i < 4 else 0.5}
    for i in range(6)
  ]
  mean_score = lambda fs: sum(f["score"] for f in fs) / float(len(fs))
  res1 = paired_group_bootstrap(frames_a, frames_b, mean_score, resamples=500, seed=20270102)
  res2 = paired_group_bootstrap(frames_a, frames_b, mean_score, resamples=500, seed=20270102)
  assert res1 == res2
  assert res1["observed_diff"] == pytest.approx(4.0 / 6.0)
  assert res1["ci_low"] > 0.0
  assert res1["n_groups"] == 6

  with pytest.raises(ValueError):
    paired_group_bootstrap(frames_a, frames_b[:-1], mean_score, resamples=100)
