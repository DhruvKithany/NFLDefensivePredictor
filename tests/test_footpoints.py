import numpy as np

from src.pipeline.footpoints import FootpointResult, estimate_footpoint


def test_body_and_player_bottom_center():
  res_body = estimate_footpoint([100, 200, 140, 300], box_type="body")
  assert isinstance(res_body, FootpointResult)
  assert res_body.footpoint_px == (120.0, 300.0)
  assert res_body.visible_feet_count == 2
  assert res_body.failure_reason is None
  assert res_body.uncertainty_px is not None and res_body.uncertainty_px > 0.0

  res_player = estimate_footpoint([100, 200, 140, 300], box_type="player")
  assert res_player.footpoint_px == res_body.footpoint_px
  assert res_player.uncertainty_px == res_body.uncertainty_px


def test_body_uncertainty_inflation_for_occlusion_and_truncation():
  clean = estimate_footpoint([100, 200, 140, 300], "body", occlusion_score=0.0, truncated=False)
  occluded = estimate_footpoint([100, 200, 140, 300], "body", occlusion_score=0.7, truncated=False)
  truncated = estimate_footpoint([100, 200, 140, 300], "body", occlusion_score=0.0, truncated=True)
  both = estimate_footpoint([100, 200, 140, 300], "body", occlusion_score=0.7, truncated=True)

  assert clean.uncertainty_px is not None
  assert occluded.uncertainty_px > clean.uncertainty_px
  assert truncated.uncertainty_px > clean.uncertainty_px
  assert both.uncertainty_px > truncated.uncertainty_px
  assert both.uncertainty_px > occluded.uncertainty_px
  assert occluded.visible_feet_count == 1
  assert truncated.visible_feet_count == 0


def test_helmet_box_refuses_direct_ground_projection():
  res = estimate_footpoint([100, 150, 125, 175], box_type="helmet")
  assert res.footpoint_px is None
  assert res.uncertainty_px is None
  assert res.visible_feet_count == 0
  assert res.failure_reason == "helmet_box_cannot_project_directly_to_ground"


def test_helmet_box_with_explicit_offset_model():
  def dummy_offset(box, occlusion_score=0.0, truncated=False):
    x1, y1, x2, y2 = box
    h = y2 - y1
    return ((x1 + x2) / 2.0, y2 + 5.0 * h, 10.0)

  res = estimate_footpoint(
    [100, 150, 125, 175],
    box_type="helmet",
    occlusion_score=0.2,
    helmet_offset_model=dummy_offset,
  )
  assert res.footpoint_px == (112.5, 300.0)
  assert res.method == "helmet_offset_model"
  assert res.failure_reason is None
  assert res.uncertainty_px is not None and res.uncertainty_px > 10.0


def test_pose_ankles_two_one_and_zero():
  res_two = estimate_footpoint(
    [100, 200, 140, 300],
    box_type="pose_ankles",
    ankles_px=[(110.0, 298.0), (130.0, 302.0)],
  )
  assert res_two.footpoint_px == (120.0, 300.0)
  assert res_two.visible_feet_count == 2
  assert res_two.method == "pose_ankles_midpoint"
  assert res_two.failure_reason is None

  res_one = estimate_footpoint(
    [100, 200, 140, 300],
    box_type="pose_ankles",
    ankles_px=[(110.0, 298.0), None],
  )
  assert res_one.footpoint_px == (110.0, 298.0)
  assert res_one.visible_feet_count == 1
  assert res_one.method == "pose_single_ankle"
  assert res_one.uncertainty_px > res_two.uncertainty_px

  res_zero = estimate_footpoint(
    [100, 200, 140, 300],
    box_type="pose_ankles",
    ankles_px=[None, (np.nan, 300.0)],
  )
  assert res_zero.footpoint_px is None
  assert res_zero.visible_feet_count == 0
  assert res_zero.failure_reason == "no_visible_ankles"


def test_invalid_box_and_unsupported_type():
  bad_box = estimate_footpoint([140, 200, 100, 300], box_type="body")
  assert bad_box.footpoint_px is None
  assert bad_box.failure_reason == "invalid_box"

  unknown = estimate_footpoint([100, 200, 140, 300], box_type="torpedo")
  assert unknown.footpoint_px is None
  assert unknown.failure_reason == "unsupported_box_type:torpedo"
