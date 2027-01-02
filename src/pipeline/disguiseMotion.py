"""Pure Python + NumPy feature extractors for pre-snap disguise and motion analysis.

Provides deterministic geometric features for:
- Cornerback press, cushion, and inside/outside leverage relative to field center (y=0).
- Safety shell disguise heuristics (Two-High / Single-High / Ambiguous / Unknown).
- Motion-response tells (displacement, cross-center, nearest-defender switches,
  following ratio, and assignment entropy proxy).
- Canonical shown-vs-played shell schema with temporal checkpoints.

Caveat: Motion leans, never proves. All metrics are geometric proxies and do not
claim direct QB read or eye-tracking inference from broadcast frames.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence, Union

import numpy as np

PointLike = Union[Sequence[float], Mapping[str, float]]

MOTION_CAVEAT = "motion leans, never proves"

SHOWN_SHELL_VALUES = ("Two-High", "Single-High", "Ambiguous", "Unknown")
PLAYED_SHELL_VALUES = ("Two-High", "Single-High", "Cover 0", "Ambiguous", "Unknown")
ROTATION_CLASSES = (
    "none",
    "two-one",
    "one-two",
    "press-bail",
    "cloud",
    "robber",
    "other",
)
TEMPORAL_CHECKPOINTS = (
    "line-set",
    "pre-motion",
    "post-motion",
    "snap",
    "snap+0.5s",
    "snap+1.0s",
)


def _to_xy_array(points: Sequence[PointLike] | None) -> np.ndarray:
    """Convert a sequence of (x, y) tuples/lists or {'x', 'y'} dicts to shape (N, 2)."""
    if not points:
        return np.empty((0, 2), dtype=np.float64)

    rows = []
    for pt in points:
        if isinstance(pt, Mapping):
            rows.append((float(pt["x"]), float(pt["y"])))
        else:
            if len(pt) < 2:
                raise ValueError(f"Each point must contain at least (x, y); got {pt!r}")
            rows.append((float(pt[0]), float(pt[1])))
    return np.asarray(rows, dtype=np.float64)


def _classify_leverage(def_y: float, rec_y: float, tol: float = 0.25) -> str:
    """Classify defender leverage relative to field center (y=0) and receiver."""
    if abs(def_y - rec_y) <= tol:
        return "head-up"
    if abs(def_y) < abs(rec_y):
        return "inside"
    return "outside"


def computeCornerCushionFeatures(
    offPts: Sequence[PointLike] | None,
    defPts: Sequence[PointLike] | None,
    losX: float = 0.0,
) -> dict[str, Any]:
    """Compute per-defender cushion, press flag, and leverage relative to nearest receiver.

    Args:
        offPts: Offensive receiver (x, y) positions.
        defPts: Defensive back (x, y) positions.
        losX: Line-of-scrimmage x-coordinate (yards).

    Returns:
        Dict with ``defenders`` list and summary keys ``pressCount``, ``avgCushion``,
        ``numOff``, and ``numDef``. Handles empty lists cleanly.
    """
    off = _to_xy_array(offPts)
    defn = _to_xy_array(defPts)

    if len(off) == 0 or len(defn) == 0:
        return {
            "defenders": [],
            "pressCount": 0,
            "avgCushion": None,
            "numOff": int(len(off)),
            "numDef": int(len(defn)),
            "losX": float(losX),
        }

    # Pairwise Euclidean distance matrix: shape (num_def, num_off)
    diff = defn[:, None, :] - off[None, :, :]
    dists = np.hypot(diff[:, :, 0], diff[:, :, 1])

    defenders_out: list[dict[str, Any]] = []
    cushions: list[float] = []
    press_count = 0

    for d_idx in range(len(defn)):
        nearest_idx = int(np.argmin(dists[d_idx]))
        cushion = float(dists[d_idx, nearest_idx])
        los_depth = float(defn[d_idx, 0] - float(losX))
        press_flag = bool(cushion <= 2.0 and abs(los_depth) <= 1.5)
        leverage = _classify_leverage(float(defn[d_idx, 1]), float(off[nearest_idx, 1]))

        if press_flag:
            press_count += 1
        cushions.append(cushion)

        defenders_out.append(
            {
                "defenderIndex": d_idx,
                "nearestReceiverIndex": nearest_idx,
                "cushion": round(cushion, 4),
                "losDepth": round(los_depth, 4),
                "pressFlag": press_flag,
                "leverage": leverage,
            }
        )

    avg_cushion = round(float(np.mean(cushions)), 4) if cushions else None
    return {
        "defenders": defenders_out,
        "pressCount": press_count,
        "avgCushion": avg_cushion,
        "numOff": int(len(off)),
        "numDef": int(len(defn)),
        "losX": float(losX),
    }


def computeSafetyShellDisguise(
    defPts: Sequence[PointLike] | None,
    losX: float = 0.0,
) -> dict[str, Any]:
    """Infer pre-snap safety shell disguise cues from the two deepest defenders.

    Depth is measured as ``x - losX``. ``showNothingAmbiguous`` is True whenever
    depths are close/ambiguous or fewer than 2 defenders are at least 8.0 yd deep.
    """
    defn = _to_xy_array(defPts)
    n_def = int(len(defn))

    if n_def < 2:
        return {
            "shownShell": "Unknown",
            "showNothingAmbiguous": True,
            "deepestIndex": 0 if n_def == 1 else None,
            "secondDeepestIndex": None,
            "deepestDepth": round(float(defn[0, 0] - float(losX)), 4) if n_def == 1 else None,
            "secondDeepestDepth": None,
            "depthDiff": None,
            "lateralSeparation": None,
            "deepDefenderCount": int(np.sum((defn[:, 0] - float(losX)) >= 8.0)) if n_def else 0,
            "losX": float(losX),
        }

    depths = defn[:, 0] - float(losX)
    order = np.argsort(-depths, kind="mergesort")
    deep1_idx = int(order[0])
    deep2_idx = int(order[1])

    deep1_depth = float(depths[deep1_idx])
    deep2_depth = float(depths[deep2_idx])
    depth_diff = float(deep1_depth - deep2_depth)
    lateral_sep = float(abs(defn[deep1_idx, 1] - defn[deep2_idx, 1]))
    deep_count = int(np.sum(depths >= 8.0))

    if deep_count == 0:
        shown_shell = "Unknown"
        ambiguous = True
    elif deep_count < 2:
        if deep1_depth >= 10.0 and depth_diff >= 3.0:
            shown_shell = "Single-High"
        else:
            shown_shell = "Ambiguous"
        # Fewer than 2 deep defenders >= 8 yd keeps ambiguity flag True per spec.
        ambiguous = True
    else:
        if depth_diff <= 2.5 and lateral_sep >= 6.0:
            shown_shell = "Two-High"
            ambiguous = False
        elif depth_diff >= 4.0:
            shown_shell = "Single-High"
            ambiguous = False
        else:
            shown_shell = "Ambiguous"
            ambiguous = True

    return {
        "shownShell": shown_shell,
        "showNothingAmbiguous": bool(ambiguous),
        "deepestIndex": deep1_idx,
        "secondDeepestIndex": deep2_idx,
        "deepestDepth": round(deep1_depth, 4),
        "secondDeepestDepth": round(deep2_depth, 4),
        "depthDiff": round(depth_diff, 4),
        "lateralSeparation": round(lateral_sep, 4),
        "deepDefenderCount": deep_count,
        "losX": float(losX),
    }


def computeMotionTellFeatures(
    preMotionOff: Sequence[PointLike] | None,
    postMotionOff: Sequence[PointLike] | None,
    preMotionDef: Sequence[PointLike] | None,
    postMotionDef: Sequence[PointLike] | None,
) -> dict[str, Any]:
    """Compute geometric motion-response tell features between pre- and post-motion.

    Measures:
    - ``maxOffLateralDisplacement``: maximum |dy| across aligned offensive players.
    - ``crossCenterFlag``: whether the primary mover crossed field center (y=0).
    - ``nearestDefenderSwitchCount``: count of offensive players whose nearest
      defender index changed between pre- and post-motion.
    - ``followingRatio``: projection of the mover's nearest pre-motion defender
      displacement onto the mover displacement vector (1.0 = exact shadow).
    - ``assignmentEntropyProxy``: normalized entropy in [0, 1] over defensive
      alignment weights (lower = concentrated/man-leaning; higher = diffuse/zone-leaning).

    Always includes ``caveat = "motion leans, never proves"``.
    """
    pre_off = _to_xy_array(preMotionOff)
    post_off = _to_xy_array(postMotionOff)
    pre_def = _to_xy_array(preMotionDef)
    post_def = _to_xy_array(postMotionDef)

    n_off = min(len(pre_off), len(post_off))
    n_def = min(len(pre_def), len(post_def))

    if n_off == 0 or n_def == 0:
        return {
            "maxOffLateralDisplacement": 0.0,
            "moverIndex": None,
            "crossCenterFlag": False,
            "nearestDefenderSwitchCount": 0,
            "followingRatio": 0.0,
            "assignmentEntropyProxy": None,
            "caveat": MOTION_CAVEAT,
        }

    pre_off = pre_off[:n_off]
    post_off = post_off[:n_off]
    pre_def = pre_def[:n_def]
    post_def = post_def[:n_def]

    off_disp = post_off - pre_off
    def_disp = post_def - pre_def

    abs_lat = np.abs(off_disp[:, 1])
    mover_idx = int(np.argmax(abs_lat))
    max_lat_disp = float(abs_lat[mover_idx])

    pre_y = float(pre_off[mover_idx, 1])
    post_y = float(post_off[mover_idx, 1])
    cross_center = bool(max_lat_disp > 1e-6 and (pre_y * post_y < 0.0))

    # Nearest defender per offensive player pre- and post-motion
    pre_dmat = np.hypot(
        pre_off[:, None, 0] - pre_def[None, :, 0],
        pre_off[:, None, 1] - pre_def[None, :, 1],
    )
    post_dmat = np.hypot(
        post_off[:, None, 0] - post_def[None, :, 0],
        post_off[:, None, 1] - post_def[None, :, 1],
    )
    pre_nearest = np.argmin(pre_dmat, axis=1)
    post_nearest = np.argmin(post_dmat, axis=1)
    switch_count = int(np.sum(pre_nearest != post_nearest))

    mover_vec = off_disp[mover_idx]
    mover_norm_sq = float(np.dot(mover_vec, mover_vec))
    if mover_norm_sq < 1e-12:
        following_ratio = 0.0
        entropy_proxy = 1.0
    else:
        shadow_idx = int(pre_nearest[mover_idx])
        following_ratio = float(np.dot(def_disp[shadow_idx], mover_vec) / mover_norm_sq)

        # Normalized entropy proxy over defenders' positive alignment with the mover.
        mover_unit = mover_vec / np.sqrt(mover_norm_sq)
        aligned = np.maximum(0.0, def_disp @ mover_unit)
        weights = aligned + 1e-6
        probs = weights / float(np.sum(weights))
        raw_entropy = -float(np.sum(probs * np.log(probs)))
        max_entropy = float(np.log(n_def)) if n_def > 1 else 1.0
        entropy_proxy = float(raw_entropy / max_entropy) if max_entropy > 0.0 else 0.0

    return {
        "maxOffLateralDisplacement": round(max_lat_disp, 4),
        "moverIndex": mover_idx if max_lat_disp > 1e-6 else None,
        "crossCenterFlag": cross_center,
        "nearestDefenderSwitchCount": switch_count,
        "followingRatio": round(following_ratio, 4),
        "assignmentEntropyProxy": round(entropy_proxy, 4),
        "caveat": MOTION_CAVEAT,
    }


def buildShownVsPlayedSchema() -> dict[str, Any]:
    """Return the canonical schema separating shown shell, played shell, rotation, and checkpoints."""
    return {
        "schemaVersion": "1.0",
        "fields": {
            "shownShell": {
                "type": "enum",
                "values": list(SHOWN_SHELL_VALUES),
                "description": "Pre-snap shell appearance prior to snap/rotation.",
            },
            "playedShell": {
                "type": "enum",
                "values": list(PLAYED_SHELL_VALUES),
                "description": "Post-snap realized coverage shell after safety rotation.",
            },
            "rotationClass": {
                "type": "enum",
                "values": list(ROTATION_CLASSES),
                "description": "Transition class describing shell disguise and post-snap movement.",
            },
            "temporalCheckpoints": {
                "type": "list[enum]",
                "values": list(TEMPORAL_CHECKPOINTS),
                "description": "Ordered observation instants for time-curve evaluation.",
            },
        },
        "shownShellValues": list(SHOWN_SHELL_VALUES),
        "playedShellValues": list(PLAYED_SHELL_VALUES),
        "rotationClass": list(ROTATION_CLASSES),
        "temporalCheckpoints": list(TEMPORAL_CHECKPOINTS),
        "constraints": {
            "hmmTrainingPolicy": "fit strictly inside train folds, frozen at decode",
            "motionCaveat": MOTION_CAVEAT,
        },
    }
