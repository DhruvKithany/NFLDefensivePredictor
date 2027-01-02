"""Field geometry, robust homography fitting, and yard-line hypothesis scoring.

Canonical coordinate frame used across downstream defensive prediction:
- `x_yards`: longitudinal distance relative to the line of scrimmage (LOS),
  positive downfield (toward the defense's end zone).
- `y_yards`: lateral distance relative to field center
  (0.0 at center, +/-26.666667 at the sidelines).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

NFL_FIELD_WIDTH_YARDS = 53.333333
NFL_FIELD_LENGTH_YARDS = 120.0
NFL_PLAYING_FIELD_MIN_X = 10.0
NFL_PLAYING_FIELD_MAX_X = 110.0
NFL_HASH_WIDTH_YARDS = 18.5 / 3.0  # 6.166667 yards between NFL hash marks
NFL_HASH_HALF_WIDTH_YARDS = NFL_HASH_WIDTH_YARDS / 2.0  # 3.083333 yards from center
NFL_YARD_LINE_SPACING_YARDS = 5.0

GRAPHIC_LINE_KINDS = frozenset({
  "graphic_line",
  "overlay",
  "tv_line",
  "los_graphic",
  "first_down_graphic",
  "broadcast_graphic",
})

VALID_HOMOGRAPHY_STATUSES = frozenset({"accepted", "degraded", "abstained"})


@dataclass
class HomographyResult:
  """Structured homography estimation result matching the Fragment 03 contract."""

  status: str
  method: str
  matrix_image_to_field: list[list[float]] | None = None
  matrix_field_to_image: list[list[float]] | None = None
  los_field_x_yards: float | None = None
  attack_direction: str | None = None
  yard_line_identities: list[dict[str, Any]] = field(default_factory=list)
  correspondences: list[dict[str, Any]] = field(default_factory=list)
  reprojection_rmse_px: float | None = None
  reprojection_p90_px: float | None = None
  field_rmse_yards: float | None = None
  field_p90_yards: float | None = None
  condition_number: float | None = None
  uncertainty: dict[str, Any] = field(
    default_factory=lambda: {"off_by_five_probability": None}
  )
  abstain_reasons: list[str] = field(default_factory=list)
  warnings: list[str] = field(default_factory=list)

  def __post_init__(self) -> None:
    if self.status not in VALID_HOMOGRAPHY_STATUSES:
      raise ValueError(
        f"Invalid HomographyResult status {self.status!r}; expected one of "
        f"{sorted(VALID_HOMOGRAPHY_STATUSES)}"
      )

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


def normalize_homography_matrix(
  matrix: Sequence[Sequence[float]] | np.ndarray,
  eps: float = 1e-12,
) -> np.ndarray | None:
  """Normalize a 3x3 homography matrix so that matrix[2, 2] == 1.0 when safely nonzero.

  Returns None if the matrix is malformed, non-finite, or abs(H[2, 2]) <= eps.
  """
  try:
    arr = np.asarray(matrix, dtype=np.float64)
  except (TypeError, ValueError):
    return None
  if arr.shape != (3, 3):
    return None
  if not np.all(np.isfinite(arr)):
    return None
  denom = float(arr[2, 2])
  if abs(denom) <= eps:
    return None
  normed = arr / denom
  # Guarantee exact 1.0 in [2, 2] to avoid tiny floating drift
  normed[2, 2] = 1.0
  return normed


def _matrix_to_list(matrix: np.ndarray) -> list[list[float]]:
  return [[float(val) for val in row] for row in matrix]


def project_points_homography(
  points: Sequence[Sequence[float]] | np.ndarray,
  matrix: Sequence[Sequence[float]] | np.ndarray,
  eps: float = 1e-12,
) -> np.ndarray:
  """Apply a 3x3 projective homography to Nx2 points."""
  pts = np.asarray(points, dtype=np.float64)
  if pts.size == 0:
    return np.zeros((0, 2), dtype=np.float64)
  if pts.ndim == 1:
    pts = pts.reshape(1, 2)
  H = np.asarray(matrix, dtype=np.float64)
  homog = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float64)])
  proj = homog @ H.T
  w = proj[:, 2:3]
  safe_w = np.where(np.abs(w) <= eps, np.nan, w)
  return proj[:, :2] / safe_w


def _is_graphic_line_correspondence(corr: Mapping[str, Any]) -> bool:
  if bool(corr.get("is_graphic_line", False)):
    return True
  kind = str(corr.get("kind", "")).strip().lower()
  source = str(corr.get("source", "")).strip().lower()
  return (kind in GRAPHIC_LINE_KINDS) or (source in GRAPHIC_LINE_KINDS)


def _is_degenerate_point_set(pts: np.ndarray, tol: float = 1e-6) -> bool:
  if pts.shape[0] < 4:
    return True
  centered = pts - np.mean(pts, axis=0, keepdims=True)
  if np.max(np.abs(centered)) <= tol:
    return True
  _, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
  if len(singular_values) < 2 or singular_values[0] <= tol:
    return True
  # Nearly collinear if minor axis spread is tiny relative to major axis
  if (singular_values[1] / singular_values[0]) < 1e-4:
    return True
  return False


def generate_yard_line_hypotheses(
  detected_x_yards: Sequence[float],
  spacing_yards: float = NFL_YARD_LINE_SPACING_YARDS,
  min_field_x: float = NFL_PLAYING_FIELD_MIN_X,
  max_field_x: float = NFL_PLAYING_FIELD_MAX_X,
  max_shift_steps: int = 2,
  anchor_field_x: float | None = None,
) -> list[dict[str, Any]]:
  """Generate competing 5-yard shift hypotheses for detected yard lines.

  If `anchor_field_x` is provided, candidate shifts are centered on that anchor
  in multiples of `spacing_yards`; otherwise shifts are applied directly to
  `detected_x_yards` from `-max_shift_steps` to `+max_shift_steps`.
  """
  if spacing_yards <= 0.0:
    raise ValueError("spacing_yards must be positive")
  if max_shift_steps < 0:
    raise ValueError("max_shift_steps must be non-negative")

  base_xs = [float(x) for x in detected_x_yards]
  if anchor_field_x is not None and len(base_xs) > 0:
    base_offset = float(anchor_field_x) - base_xs[0]
    base_offset = round(base_offset / spacing_yards) * spacing_yards
  else:
    base_offset = 0.0

  hypotheses: list[dict[str, Any]] = []
  for step in range(-max_shift_steps, max_shift_steps + 1):
    shift = base_offset + step * float(spacing_yards)
    mapped_xs = [x + shift for x in base_xs]
    is_valid = all(min_field_x - 1e-6 <= mx <= max_field_x + 1e-6 for mx in mapped_xs)
    hyp_id = f"shift_{shift:+.1f}".replace("+", "p").replace("-", "m").replace(".", "d")
    hypotheses.append({
      "hypothesis_id": hyp_id,
      "shift_step": step,
      "shift_yards": float(shift),
      "mapped_x_yards": mapped_xs,
      "mapping": [
        {"line_index": idx, "detected_x_yards": bx, "field_x_yards": mx}
        for idx, (bx, mx) in enumerate(zip(base_xs, mapped_xs))
      ],
      "is_valid_range": is_valid,
    })
  return hypotheses


def score_yard_line_hypotheses(
  hypotheses: Sequence[Mapping[str, Any]],
  evidence: Mapping[str, Any] | None = None,
  temperature: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
  """Score competing yard-line hypotheses and compute `off_by_five_probability`.

  Supported optional `evidence` keys:
  - `log_scores`: mapping of `hypothesis_id` -> float log-score (higher is better)
  - `shift_prior_center`: float preferred `shift_yards`
  - `shift_prior_sigma`: float Gaussian prior std in yards (default 5.0)
  - `expected_field_xs`: sequence of observed/known yard-line x values (yards)
  - `expected_field_sigma`: float std for matching `expected_field_xs` (default 2.5)
  - `invalid_range_penalty`: float subtracted when `is_valid_range` is False (default 6.0)
  - `reprojection_penalties`: mapping of `hypothesis_id` -> float residual penalty
  """
  if temperature <= 0.0:
    raise ValueError("temperature must be positive")
  if not hypotheses:
    return [], {
      "off_by_five_probability": 0.0,
      "top_hypothesis_weight": 0.0,
      "num_hypotheses": 0,
      "best_shift_yards": None,
      "shift_entropy": 0.0,
    }

  ev = evidence or {}
  log_scores_map = ev.get("log_scores") or {}
  reproj_penalties = ev.get("reprojection_penalties") or {}
  prior_center = ev.get("shift_prior_center")
  prior_sigma = max(1e-6, float(ev.get("shift_prior_sigma", 5.0)))
  expected_xs = ev.get("expected_field_xs")
  expected_sigma = max(1e-6, float(ev.get("expected_field_sigma", 2.5)))
  invalid_penalty = float(ev.get("invalid_range_penalty", 6.0))

  raw_scores: list[float] = []
  enriched: list[dict[str, Any]] = []
  for hyp in hypotheses:
    h_copy = dict(hyp)
    h_id = str(h_copy.get("hypothesis_id", ""))
    shift = float(h_copy.get("shift_yards", 0.0))
    score = float(h_copy.get("log_score", 0.0))

    if h_id in log_scores_map:
      score += float(log_scores_map[h_id])
    if h_id in reproj_penalties:
      score -= float(reproj_penalties[h_id])
    if prior_center is not None:
      z = (shift - float(prior_center)) / prior_sigma
      score -= 0.5 * z * z
    if expected_xs is not None and h_copy.get("mapped_x_yards"):
      mapped = [float(x) for x in h_copy["mapped_x_yards"]]
      exp_list = [float(x) for x in expected_xs]
      if exp_list:
        for ex in exp_list:
          nearest = min(abs(mx - ex) for mx in mapped)
          z = nearest / expected_sigma
          score -= 0.5 * z * z
    if not h_copy.get("is_valid_range", True):
      score -= invalid_penalty

    h_copy["log_score"] = float(score)
    raw_scores.append(score / temperature)
    enriched.append(h_copy)

  max_score = max(raw_scores)
  exp_vals = [math.exp(s - max_score) for s in raw_scores]
  denom = sum(exp_vals)
  weights = [v / denom for v in exp_vals] if denom > 0.0 else [1.0 / len(exp_vals)] * len(exp_vals)

  for h_copy, w in zip(enriched, weights):
    h_copy["weight"] = float(w)

  enriched.sort(key=lambda item: (-item["weight"], abs(float(item.get("shift_yards", 0.0)))))
  best_shift = float(enriched[0].get("shift_yards", 0.0))
  off_by_five_prob = sum(
    float(item["weight"])
    for item in enriched
    if abs(abs(float(item.get("shift_yards", 0.0)) - best_shift) - NFL_YARD_LINE_SPACING_YARDS) < 1e-4
  )
  entropy = -sum(w * math.log(w) for w in weights if w > 0.0)

  uncertainty = {
    "off_by_five_probability": float(round(off_by_five_prob, 6)),
    "top_hypothesis_weight": float(round(enriched[0]["weight"], 6)),
    "num_hypotheses": len(enriched),
    "best_shift_yards": best_shift,
    "shift_entropy": float(round(entropy, 6)),
  }
  return enriched, uncertainty


def fit_robust_homography(
  correspondences: Sequence[Mapping[str, Any]],
  min_correspondences: int = 4,
  ransac_reproj_thresh_px: float = 4.0,
  max_condition_number: float = 1e6,
  accepted_rmse_px: float = 3.0,
  accepted_field_rmse_yards: float = 1.0,
  degraded_rmse_px: float = 8.0,
  degraded_field_rmse_yards: float = 2.5,
  max_off_by_five_for_accepted: float = 0.25,
  los_field_x_yards: float | None = None,
  attack_direction: str | None = "right",
  yard_line_identities: list[dict[str, Any]] | None = None,
  method: str = "ransac-correspondences",
  uncertainty: dict[str, Any] | None = None,
) -> HomographyResult:
  """Fit a robust planar homography between image pixels and field yards via OpenCV RANSAC."""
  effective_min = max(4, int(min_correspondences))
  base_uncertainty = dict(uncertainty) if uncertainty is not None else {"off_by_five_probability": None}
  base_uncertainty.setdefault("off_by_five_probability", None)
  identities = list(yard_line_identities) if yard_line_identities is not None else []
  corr_list = [dict(c) for c in correspondences]

  if not corr_list:
    return HomographyResult(
      status="abstained",
      method=method,
      los_field_x_yards=los_field_x_yards,
      attack_direction=attack_direction,
      yard_line_identities=identities,
      correspondences=[],
      uncertainty=base_uncertainty,
      abstain_reasons=["insufficient_correspondences"],
    )

  non_graphic = [c for c in corr_list if not _is_graphic_line_correspondence(c)]
  excluded_graphic = len(corr_list) - len(non_graphic)
  warnings: list[str] = []

  if len(non_graphic) == 0:
    return HomographyResult(
      status="abstained",
      method=method,
      los_field_x_yards=los_field_x_yards,
      attack_direction=attack_direction,
      yard_line_identities=identities,
      correspondences=corr_list,
      uncertainty=base_uncertainty,
      abstain_reasons=["graphic_line_only_correspondences"],
      warnings=["All correspondences were broadcast graphic overlays and excluded."],
    )

  if excluded_graphic > 0:
    warnings.append(f"Excluded {excluded_graphic} graphic-line correspondence(s) from fitting.")

  if len(non_graphic) < effective_min:
    return HomographyResult(
      status="abstained",
      method=method,
      los_field_x_yards=los_field_x_yards,
      attack_direction=attack_direction,
      yard_line_identities=identities,
      correspondences=corr_list,
      uncertainty=base_uncertainty,
      abstain_reasons=[
        f"insufficient_correspondences:{len(non_graphic)}<{effective_min}"
      ],
      warnings=warnings,
    )

  try:
    img_pts = np.asarray([c["image_px"] for c in non_graphic], dtype=np.float64)
    field_pts = np.asarray([c["field_yards"] for c in non_graphic], dtype=np.float64)
  except (KeyError, TypeError, ValueError):
    return HomographyResult(
      status="abstained",
      method=method,
      los_field_x_yards=los_field_x_yards,
      attack_direction=attack_direction,
      yard_line_identities=identities,
      correspondences=corr_list,
      uncertainty=base_uncertainty,
      abstain_reasons=["malformed_correspondences"],
      warnings=warnings,
    )

  if (
    img_pts.shape != (len(non_graphic), 2)
    or field_pts.shape != (len(non_graphic), 2)
    or not np.all(np.isfinite(img_pts))
    or not np.all(np.isfinite(field_pts))
  ):
    return HomographyResult(
      status="abstained",
      method=method,
      los_field_x_yards=los_field_x_yards,
      attack_direction=attack_direction,
      yard_line_identities=identities,
      correspondences=corr_list,
      uncertainty=base_uncertainty,
      abstain_reasons=["malformed_correspondences"],
      warnings=warnings,
    )

  if _is_degenerate_point_set(img_pts) or _is_degenerate_point_set(field_pts):
    return HomographyResult(
      status="abstained",
      method=method,
      los_field_x_yards=los_field_x_yards,
      attack_direction=attack_direction,
      yard_line_identities=identities,
      correspondences=corr_list,
      uncertainty=base_uncertainty,
      abstain_reasons=["degenerate_correspondence_geometry"],
      warnings=warnings,
    )

  H_f2i_raw, inlier_mask = cv2.findHomography(
    field_pts,
    img_pts,
    method=cv2.RANSAC,
    ransacReprojThreshold=float(ransac_reproj_thresh_px),
  )

  if H_f2i_raw is None or inlier_mask is None:
    return HomographyResult(
      status="abstained",
      method=method,
      los_field_x_yards=los_field_x_yards,
      attack_direction=attack_direction,
      yard_line_identities=identities,
      correspondences=corr_list,
      uncertainty=base_uncertainty,
      abstain_reasons=["ransac_failed"],
      warnings=warnings,
    )

  inliers = inlier_mask.ravel().astype(bool)
  n_inliers = int(np.sum(inliers))
  if n_inliers < effective_min:
    return HomographyResult(
      status="abstained",
      method=method,
      los_field_x_yards=los_field_x_yards,
      attack_direction=attack_direction,
      yard_line_identities=identities,
      correspondences=corr_list,
      uncertainty=base_uncertainty,
      abstain_reasons=[f"insufficient_inliers:{n_inliers}<{effective_min}"],
      warnings=warnings,
    )

  H_f2i = normalize_homography_matrix(H_f2i_raw)
  if H_f2i is None:
    return HomographyResult(
      status="abstained",
      method=method,
      los_field_x_yards=los_field_x_yards,
      attack_direction=attack_direction,
      yard_line_identities=identities,
      correspondences=corr_list,
      uncertainty=base_uncertainty,
      abstain_reasons=["degenerate_homography_normalization"],
      warnings=warnings,
    )

  try:
    H_i2f_raw = np.linalg.inv(H_f2i)
  except np.linalg.LinAlgError:
    return HomographyResult(
      status="abstained",
      method=method,
      los_field_x_yards=los_field_x_yards,
      attack_direction=attack_direction,
      yard_line_identities=identities,
      correspondences=corr_list,
      uncertainty=base_uncertainty,
      abstain_reasons=["singular_homography"],
      warnings=warnings,
    )

  H_i2f = normalize_homography_matrix(H_i2f_raw)
  if H_i2f is None:
    return HomographyResult(
      status="abstained",
      method=method,
      los_field_x_yards=los_field_x_yards,
      attack_direction=attack_direction,
      yard_line_identities=identities,
      correspondences=corr_list,
      uncertainty=base_uncertainty,
      abstain_reasons=["degenerate_inverse_homography"],
      warnings=warnings,
    )

  cond_f2i = float(np.linalg.cond(H_f2i))
  cond_i2f = float(np.linalg.cond(H_i2f))
  cond_num = max(cond_f2i, cond_i2f)
  if not math.isfinite(cond_num) or cond_num > float(max_condition_number):
    return HomographyResult(
      status="abstained",
      method=method,
      los_field_x_yards=los_field_x_yards,
      attack_direction=attack_direction,
      yard_line_identities=identities,
      correspondences=corr_list,
      condition_number=cond_num if math.isfinite(cond_num) else None,
      uncertainty=base_uncertainty,
      abstain_reasons=["high_condition_number"],
      warnings=warnings,
    )

  # Annotate inlier flags on copy of correspondences
  annotated_corrs: list[dict[str, Any]] = []
  non_graphic_idx = 0
  for orig in corr_list:
    rec = dict(orig)
    if _is_graphic_line_correspondence(orig):
      rec["inlier"] = False
      rec["excluded_reason"] = "graphic_line"
    else:
      rec["inlier"] = bool(inliers[non_graphic_idx])
      non_graphic_idx += 1
    annotated_corrs.append(rec)

  inlier_field = field_pts[inliers]
  inlier_img = img_pts[inliers]
  reproj_img = project_points_homography(inlier_field, H_f2i)
  reproj_field = project_points_homography(inlier_img, H_i2f)

  if not np.all(np.isfinite(reproj_img)) or not np.all(np.isfinite(reproj_field)):
    return HomographyResult(
      status="abstained",
      method=method,
      los_field_x_yards=los_field_x_yards,
      attack_direction=attack_direction,
      yard_line_identities=identities,
      correspondences=annotated_corrs,
      condition_number=cond_num,
      uncertainty=base_uncertainty,
      abstain_reasons=["non_finite_reprojection"],
      warnings=warnings,
    )

  px_errs = np.linalg.norm(reproj_img - inlier_img, axis=1)
  field_errs = np.linalg.norm(reproj_field - inlier_field, axis=1)

  reproj_rmse_px = float(np.sqrt(np.mean(px_errs ** 2)))
  reproj_p90_px = float(np.percentile(px_errs, 90))
  field_rmse_yds = float(np.sqrt(np.mean(field_errs ** 2)))
  field_p90_yds = float(np.percentile(field_errs, 90))

  if n_inliers < len(non_graphic):
    n_outliers = len(non_graphic) - n_inliers
    warnings.append(f"RANSAC rejected {n_outliers} outlier correspondence(s).")

  abstain_reasons: list[str] = []
  if reproj_rmse_px > degraded_rmse_px or field_rmse_yds > degraded_field_rmse_yards:
    status = "abstained"
    if reproj_rmse_px > degraded_rmse_px:
      abstain_reasons.append("reprojection_rmse_exceeded")
    if field_rmse_yds > degraded_field_rmse_yards:
      abstain_reasons.append("field_rmse_exceeded")
  else:
    off_by_five = base_uncertainty.get("off_by_five_probability")
    high_shift_risk = (
      off_by_five is not None
      and float(off_by_five) > max_off_by_five_for_accepted
    )
    if high_shift_risk:
      warnings.append(
        f"High off-by-5-yard ambiguity (p={float(off_by_five):.3f})."
      )
    if (
      reproj_rmse_px <= accepted_rmse_px
      and field_rmse_yds <= accepted_field_rmse_yards
      and not high_shift_risk
    ):
      status = "accepted"
    else:
      status = "degraded"
      if reproj_rmse_px > accepted_rmse_px:
        warnings.append("Pixel reprojection RMSE in degraded band.")
      if field_rmse_yds > accepted_field_rmse_yards:
        warnings.append("Field RMSE in degraded band.")

  return HomographyResult(
    status=status,
    method=method,
    matrix_image_to_field=_matrix_to_list(H_i2f) if status != "abstained" else None,
    matrix_field_to_image=_matrix_to_list(H_f2i) if status != "abstained" else None,
    los_field_x_yards=float(los_field_x_yards) if los_field_x_yards is not None else None,
    attack_direction=attack_direction,
    yard_line_identities=identities,
    correspondences=annotated_corrs,
    reprojection_rmse_px=reproj_rmse_px,
    reprojection_p90_px=reproj_p90_px,
    field_rmse_yards=field_rmse_yds,
    field_p90_yards=field_p90_yds,
    condition_number=cond_num,
    uncertainty=base_uncertainty,
    abstain_reasons=abstain_reasons,
    warnings=warnings,
  )


def canonical_from_field(
  field_x_yards: float | Sequence[float] | np.ndarray,
  field_y_yards: float | Sequence[float] | np.ndarray,
  los_field_x_yards: float,
  attack_direction: str,
  field_width_yards: float = NFL_FIELD_WIDTH_YARDS,
  field_length_yards: float = NFL_FIELD_LENGTH_YARDS,
) -> tuple[float | np.ndarray, float | np.ndarray]:
  """Convert absolute field coordinates to canonical offense-relative frame.

  Matches `src/phase2Features.normalizePlayCoords` when ballY is field center:
  - `attack_direction == "right"`:
      x_canon = field_x_yards - los_field_x_yards
      y_canon = field_y_yards - (field_width_yards / 2.0)
  - `attack_direction == "left"`:
      x_canon = (field_length_yards - field_x_yards) - (field_length_yards - los_field_x_yards)
              = los_field_x_yards - field_x_yards
      y_canon = (field_width_yards - field_y_yards) - (field_width_yards / 2.0)
              = (field_width_yards / 2.0) - field_y_yards
  """
  direction = str(attack_direction).strip().lower()
  if direction not in ("right", "left"):
    raise ValueError(
      f"attack_direction must be 'right' or 'left', got {attack_direction!r}"
    )

  is_scalar = np.ndim(field_x_yards) == 0 and np.ndim(field_y_yards) == 0
  x_arr = np.asarray(field_x_yards, dtype=np.float64)
  y_arr = np.asarray(field_y_yards, dtype=np.float64)
  center_y = float(field_width_yards) / 2.0
  los_x = float(los_field_x_yards)

  if direction == "left":
    nx = float(field_length_yards) - x_arr
    ny = float(field_width_yards) - y_arr
    n_los = float(field_length_yards) - los_x
    n_center = float(field_width_yards) - center_y
  else:
    nx = x_arr
    ny = y_arr
    n_los = los_x
    n_center = center_y

  x_canon = nx - n_los
  y_canon = ny - n_center
  if is_scalar:
    return float(x_canon), float(y_canon)
  return x_canon, y_canon
