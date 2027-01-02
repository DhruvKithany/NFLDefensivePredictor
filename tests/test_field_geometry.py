import numpy as np
import pytest

from src.phase2Features import normalizePlayCoords
from src.pipeline.fieldGeometry import (
  NFL_FIELD_WIDTH_YARDS,
  NFL_HASH_HALF_WIDTH_YARDS,
  NFL_HASH_WIDTH_YARDS,
  HomographyResult,
  canonical_from_field,
  fit_robust_homography,
  generate_yard_line_hypotheses,
  normalize_homography_matrix,
  project_points_homography,
  score_yard_line_hypotheses,
)


def _make_synthetic_homography_corrs(noise_px=0.0, seed=0):
  # Known realistic perspective matrix mapping field (x in 30..70, y in 5..48) -> 1280x720 image
  H_true = np.array([
    [18.0, -3.2, 60.0],
    [0.4, 9.5, 110.0],
    [0.0005, 0.0028, 1.0],
  ], dtype=np.float64)
  field_pts = np.array([
    [30.0, 6.0],
    [40.0, 6.0],
    [50.0, 6.0],
    [60.0, 6.0],
    [30.0, 26.666667],
    [45.0, 26.666667],
    [60.0, 26.666667],
    [30.0, 47.0],
    [45.0, 47.0],
    [60.0, 47.0],
  ], dtype=np.float64)
  img_pts = project_points_homography(field_pts, H_true)
  if noise_px > 0.0:
    rng = np.random.default_rng(seed)
    img_pts = img_pts + rng.normal(0.0, noise_px, size=img_pts.shape)
  corrs = [
    {"image_px": img_pts[i].tolist(), "field_yards": field_pts[i].tolist(), "kind": "yard_line"}
    for i in range(len(field_pts))
  ]
  return H_true, corrs


def test_nfl_constants():
  assert np.isclose(NFL_FIELD_WIDTH_YARDS, 53.333333, atol=1e-6)
  assert np.isclose(NFL_HASH_WIDTH_YARDS, 18.5 / 3.0, atol=1e-6)
  assert np.isclose(NFL_HASH_HALF_WIDTH_YARDS, NFL_HASH_WIDTH_YARDS / 2.0, atol=1e-6)
  assert np.isclose(NFL_HASH_HALF_WIDTH_YARDS, 3.0833333, atol=1e-5)


def test_normalize_homography_matrix():
  raw = np.array([[4.0, 2.0, 6.0], [0.0, 8.0, 10.0], [0.002, 0.004, 2.0]])
  normed = normalize_homography_matrix(raw)
  assert normed is not None
  assert normed[2, 2] == 1.0
  assert np.allclose(normed, raw / 2.0)

  # Zero H[2,2] returns None safely
  zero_corner = raw.copy()
  zero_corner[2, 2] = 0.0
  assert normalize_homography_matrix(zero_corner) is None

  # Wrong shape and non-finite return None
  assert normalize_homography_matrix([[1.0, 0.0], [0.0, 1.0]]) is None
  bad = raw.copy()
  bad[0, 0] = np.nan
  assert normalize_homography_matrix(bad) is None


def test_yard_line_hypotheses_and_off_by_five_probability():
  hyps = generate_yard_line_hypotheses([40.0, 45.0, 50.0, 55.0], max_shift_steps=2)
  assert len(hyps) == 5
  assert [h["shift_yards"] for h in hyps] == [-10.0, -5.0, 0.0, 5.0, 10.0]

  # Strong evidence for shift 0.0 -> low off_by_five_probability
  scored, unc = score_yard_line_hypotheses(
    hyps,
    evidence={"shift_prior_center": 0.0, "shift_prior_sigma": 2.0},
  )
  assert np.isclose(sum(h["weight"] for h in scored), 1.0, atol=1e-9)
  assert scored[0]["shift_yards"] == 0.0
  assert unc["off_by_five_probability"] < 0.15

  # Symmetric tie between 0.0 and +5.0 -> high off_by_five_probability (~0.5)
  tied_scored, tied_unc = score_yard_line_hypotheses(
    hyps,
    evidence={"shift_prior_center": 2.5, "shift_prior_sigma": 2.0},
  )
  assert np.isclose(sum(h["weight"] for h in tied_scored), 1.0, atol=1e-9)
  assert tied_unc["off_by_five_probability"] > 0.40


def test_fit_robust_homography_accepted_and_normalized():
  H_true, corrs = _make_synthetic_homography_corrs(noise_px=0.2, seed=7)
  res = fit_robust_homography(
    corrs,
    los_field_x_yards=45.0,
    attack_direction="right",
    uncertainty={"off_by_five_probability": 0.05},
  )
  assert isinstance(res, HomographyResult)
  assert res.status == "accepted"
  assert res.matrix_image_to_field is not None
  assert res.matrix_field_to_image is not None
  assert res.matrix_image_to_field[2][2] == 1.0
  assert res.matrix_field_to_image[2][2] == 1.0
  assert res.reprojection_rmse_px is not None and res.reprojection_rmse_px < 1.0
  assert res.reprojection_p90_px is not None and res.reprojection_p90_px < 2.0
  assert res.field_rmse_yards is not None and res.field_rmse_yards < 0.2
  assert res.field_p90_yards is not None and res.field_p90_yards < 0.5
  assert res.condition_number is not None and res.condition_number < 1e6
  assert res.uncertainty["off_by_five_probability"] == 0.05

  payload = res.to_dict()
  assert payload["status"] == "accepted"
  assert payload["los_field_x_yards"] == 45.0

  # Verify recovered H_f2i matches ground truth closely
  assert np.allclose(res.matrix_field_to_image, H_true, rtol=1e-2, atol=2.0)


def test_fit_robust_homography_rejects_outlier():
  _, corrs = _make_synthetic_homography_corrs(noise_px=0.0)
  corrs.append({"image_px": [50.0, 680.0], "field_yards": [65.0, 10.0], "kind": "yard_line"})
  res = fit_robust_homography(corrs, ransac_reproj_thresh_px=3.0)
  assert res.status == "accepted"
  assert res.correspondences[-1]["inlier"] is False
  assert any("outlier" in w.lower() for w in res.warnings)


def test_fit_robust_homography_abstains_cases():
  # Too few correspondences
  _, corrs = _make_synthetic_homography_corrs()
  res_few = fit_robust_homography(corrs[:3], min_correspondences=4)
  assert res_few.status == "abstained"
  assert any("insufficient_correspondences" in r for r in res_few.abstain_reasons)

  # Graphic-line-only correspondences
  graphic_only = [dict(c, kind="graphic_line") for c in corrs[:6]]
  res_gfx = fit_robust_homography(graphic_only)
  assert res_gfx.status == "abstained"
  assert "graphic_line_only_correspondences" in res_gfx.abstain_reasons

  # Collinear degenerate points
  collinear = [
    {"image_px": [100.0 + 20.0 * i, 200.0], "field_yards": [30.0 + 5.0 * i, 20.0]}
    for i in range(6)
  ]
  res_col = fit_robust_homography(collinear)
  assert res_col.status == "abstained"
  assert "degenerate_correspondence_geometry" in res_col.abstain_reasons

  # High condition number threshold forces abstention
  res_cond = fit_robust_homography(corrs, max_condition_number=1.5)
  assert res_cond.status == "abstained"
  assert "high_condition_number" in res_cond.abstain_reasons


def test_fit_robust_homography_excludes_graphic_lines_and_degrades_on_shift_risk():
  _, corrs = _make_synthetic_homography_corrs(noise_px=0.0)
  mixed = corrs + [{"image_px": [10.0, 10.0], "field_yards": [50.0, 20.0], "is_graphic_line": True}]
  res = fit_robust_homography(
    mixed,
    uncertainty={"off_by_five_probability": 0.45},
  )
  assert res.status == "degraded"
  assert res.correspondences[-1]["excluded_reason"] == "graphic_line"
  assert any("graphic-line" in w.lower() for w in res.warnings)
  assert any("off-by-5" in w.lower() for w in res.warnings)


def test_homography_result_invalid_status():
  with pytest.raises(ValueError):
    HomographyResult(status="invalid", method="test")


def test_canonical_from_field_symmetry_and_repo_match():
  los_r = 42.0
  fx_r = np.array([42.0, 47.0, 54.0, 38.0])
  fy_r = np.array([26.6666665, 16.6666665, 36.6666665, 20.0])

  # Reflected play moving left
  los_l = 120.0 - los_r
  fx_l = 120.0 - fx_r
  fy_l = NFL_FIELD_WIDTH_YARDS - fy_r

  xr, yr = canonical_from_field(fx_r, fy_r, los_r, "right")
  xl, yl = canonical_from_field(fx_l, fy_l, los_l, "left")

  assert np.allclose(xr, xl, atol=1e-9)
  assert np.allclose(yr, yl, atol=1e-9)
  assert np.isclose(xr[0], 0.0)
  assert np.isclose(xr[1], 5.0)
  assert np.isclose(xr[3], -4.0)

  # Matches phase2Features.normalizePlayCoords
  nrx, nry = normalizePlayCoords(
    fx_l, fy_l, "left", los_l, NFL_FIELD_WIDTH_YARDS / 2.0,
    fieldLen=120.0, fieldWid=NFL_FIELD_WIDTH_YARDS,
  )
  assert np.allclose(xl, nrx, atol=1e-9)
  assert np.allclose(yl, nry, atol=1e-9)

  # Scalar call
  sx, sy = canonical_from_field(50.0, NFL_FIELD_WIDTH_YARDS / 2.0 + 3.0, 45.0, "right")
  assert isinstance(sx, float) and isinstance(sy, float)
  assert np.isclose(sx, 5.0) and np.isclose(sy, 3.0)

  with pytest.raises(ValueError):
    canonical_from_field(50.0, 20.0, 45.0, "up")
