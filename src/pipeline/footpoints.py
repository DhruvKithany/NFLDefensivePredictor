"""Ground-plane footpoint estimation with explicit helmet refusal and uncertainty."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Callable, Sequence


@dataclass
class FootpointResult:
  """Result of estimating a player's image-space ground-plane contact point."""

  footpoint_px: tuple[float, float] | None
  uncertainty_px: float | None
  method: str
  visible_feet_count: int
  occlusion_score: float
  failure_reason: str | None = None

  def to_dict(self) -> dict[str, Any]:
    return asdict(self)


def _clamp_unit(value: float) -> float:
  fv = float(value)
  if not math.isfinite(fv):
    return 0.0
  return max(0.0, min(1.0, fv))


def _validate_box(box_xyxy: Sequence[float] | None) -> tuple[float, float, float, float] | None:
  if box_xyxy is None or len(box_xyxy) != 4:
    return None
  try:
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
  except (TypeError, ValueError):
    return None
  if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
    return None
  if x2 <= x1 or y2 <= y1:
    return None
  return x1, y1, x2, y2


def _valid_ankles(
  ankles_px: Sequence[Sequence[float] | None] | None,
) -> list[tuple[float, float]]:
  if not ankles_px:
    return []
  valid: list[tuple[float, float]] = []
  for pt in ankles_px:
    if pt is None or len(pt) != 2:
      continue
    try:
      ax, ay = float(pt[0]), float(pt[1])
    except (TypeError, ValueError):
      continue
    if math.isfinite(ax) and math.isfinite(ay):
      valid.append((ax, ay))
  return valid


def estimate_footpoint(
  box_xyxy: Sequence[float] | None,
  box_type: str,
  occlusion_score: float = 0.0,
  truncated: bool = False,
  ankles_px: Sequence[Sequence[float] | None] | None = None,
  helmet_offset_model: Callable[..., tuple[float, ...]] | None = None,
) -> FootpointResult:
  """Estimate image-space ground-plane footpoint for a player detection.

  Box types:
  - `body` / `player`: bottom-center of bounding box with uncertainty inflated
    for occlusion and truncation.
  - `helmet`: strictly refused for direct ground-plane projection unless an
    explicit `helmet_offset_model` callable is supplied.
  - `pose_ankles`: midpoint of visible ankles, or single visible ankle with
    inflated uncertainty.
  """
  occ = _clamp_unit(occlusion_score)
  btype = str(box_type).strip().lower()

  if btype == "helmet":
    if helmet_offset_model is None:
      return FootpointResult(
        footpoint_px=None,
        uncertainty_px=None,
        method="helmet_refused",
        visible_feet_count=0,
        occlusion_score=occ,
        failure_reason="helmet_box_cannot_project_directly_to_ground",
      )
    box = _validate_box(box_xyxy)
    if box is None:
      return FootpointResult(
        footpoint_px=None,
        uncertainty_px=None,
        method="helmet_offset_model",
        visible_feet_count=0,
        occlusion_score=occ,
        failure_reason="invalid_box",
      )
    raw = helmet_offset_model(box, occlusion_score=occ, truncated=bool(truncated))
    fx, fy = float(raw[0]), float(raw[1])
    base_unc = float(raw[2]) if len(raw) >= 3 else 12.0
    unc = base_unc * (1.0 + 1.5 * occ)
    if truncated:
      unc = unc * 1.5 + 8.0
    return FootpointResult(
      footpoint_px=(fx, fy),
      uncertainty_px=float(unc),
      method="helmet_offset_model",
      visible_feet_count=0,
      occlusion_score=occ,
      failure_reason=None,
    )

  if btype == "pose_ankles":
    valid = _valid_ankles(ankles_px)
    if len(valid) == 0:
      return FootpointResult(
        footpoint_px=None,
        uncertainty_px=None,
        method="pose_ankles_missing",
        visible_feet_count=0,
        occlusion_score=occ,
        failure_reason="no_visible_ankles",
      )
    if len(valid) >= 2:
      used = valid[:2]
      fx = (used[0][0] + used[1][0]) / 2.0
      fy = (used[0][1] + used[1][1]) / 2.0
      base_unc = 2.0
      unc = base_unc * (1.0 + 1.5 * occ)
      if truncated:
        unc = unc * 1.5 + 4.0
      return FootpointResult(
        footpoint_px=(float(fx), float(fy)),
        uncertainty_px=float(unc),
        method="pose_ankles_midpoint",
        visible_feet_count=2,
        occlusion_score=occ,
        failure_reason=None,
      )
    # Exactly 1 visible ankle -> inflated uncertainty relative to midpoint
    fx, fy = valid[0]
    base_unc = 6.0
    unc = base_unc * (1.0 + 1.5 * occ)
    if truncated:
      unc = unc * 1.5 + 6.0
    return FootpointResult(
      footpoint_px=(float(fx), float(fy)),
      uncertainty_px=float(unc),
      method="pose_single_ankle",
      visible_feet_count=1,
      occlusion_score=occ,
      failure_reason=None,
    )

  if btype in ("body", "player"):
    box = _validate_box(box_xyxy)
    if box is None:
      return FootpointResult(
        footpoint_px=None,
        uncertainty_px=None,
        method="box_bottom_center",
        visible_feet_count=0,
        occlusion_score=occ,
        failure_reason="invalid_box",
      )
    x1, y1, x2, y2 = box
    box_h = y2 - y1
    fx = (x1 + x2) / 2.0
    fy = float(y2)
    base_unc = max(2.0, 0.04 * box_h)
    unc = base_unc * (1.0 + 2.0 * occ)
    if truncated:
      unc = unc * 2.0 + 6.0
      visible_feet = 0
      method = "box_bottom_center_truncated"
    else:
      visible_feet = 1 if occ >= 0.5 else 2
      method = "box_bottom_center"
    return FootpointResult(
      footpoint_px=(float(fx), float(fy)),
      uncertainty_px=float(unc),
      method=method,
      visible_feet_count=visible_feet,
      occlusion_score=occ,
      failure_reason=None,
    )

  return FootpointResult(
    footpoint_px=None,
    uncertainty_px=None,
    method="unsupported",
    visible_feet_count=0,
    occlusion_score=occ,
    failure_reason=f"unsupported_box_type:{btype}",
  )
