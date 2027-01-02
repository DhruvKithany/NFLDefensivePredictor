"""Detector evaluation, registry, and benchmark utilities for NFLDefensivePredictor."""

from src.detector.metrics import (
  FALSE_POSITIVE_BUCKETS,
  MatchResult,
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
from src.detector.registry import (
  BUILTIN_DETECTOR_PROFILES,
  DetectorProfile,
  DetectorWeightsMismatch,
  compute_sha256,
  load_detector_profile,
  validate_registry_entry,
  verify_weights_sha256,
)

__all__ = [
  "BUILTIN_DETECTOR_PROFILES",
  "DetectorProfile",
  "DetectorWeightsMismatch",
  "FALSE_POSITIVE_BUCKETS",
  "MatchResult",
  "average_precision",
  "classify_false_positive",
  "compute_center_inside_rate",
  "compute_count_metrics",
  "compute_detection_metrics",
  "compute_sha256",
  "compute_small_box_metrics",
  "compute_team_metrics",
  "iou",
  "load_detector_profile",
  "match_frame",
  "paired_group_bootstrap",
  "validate_registry_entry",
  "verify_weights_sha256",
  "wilson_interval",
]
