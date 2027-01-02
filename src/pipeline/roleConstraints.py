"""Constrained pre-snap role, package, and alignment validation utilities.

Terminology (kept strictly separate across this pipeline):
- ``rosterPosition``: Canonical depth-chart / identity position (e.g., QB, RB,
  WR, TE, OL, DL, LB, DB). Determined by roster identity, NOT geometry alone.
- ``alignmentRole``: Geometric pre-snap alignment relative to the line of
  scrimmage (LOS) and core (e.g., QB, OL, SKILL; plus ``on_line`` vs
  ``backfield`` zone). A detached TE still has ``rosterPosition="TE"`` even when
  aligned wide with ``alignmentRole="SKILL"``.
- ``personnel``: Offensive grouping counted by roster position (e.g., ``11`` =
  1 RB, 1 TE, 3 WR; ``12`` = 1 RB, 2 TE, 2 WR). A detached TE stays 12 personnel.
- ``formation``: Spatial shell/arrangement on the field (e.g., shotgun, empty,
  trips, two-high shell).

Pure Python + NumPy with zero extra required dependencies.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ALIGNMENT_CAVEAT = "alignment role only; roster position is separate"

_OFFENSE_META_KEYS = frozenset({"line", "backfield", "on_line", "total"})

_DEFENSIVE_PACKAGES: Dict[int, str] = {
    4: "base",
    5: "nickel",
    6: "dime",
    7: "quarter",
}


def getDefensivePackage(dbCount: Optional[int]) -> str:
    """Map integer defensive back (DB) count to a defensive package label.

    Does not infer ``rosterPosition`` beyond the supplied DB count.
    Returns ``"base"`` (4), ``"nickel"`` (5), ``"dime"`` (6), ``"quarter"`` (7),
    ``"heavy"`` (<4 and >=0), or ``"unknown"`` for invalid/missing values.
    """
    if dbCount is None or isinstance(dbCount, bool) or not isinstance(dbCount, (int, np.integer)):
        return "unknown"
    count = int(dbCount)
    if count < 0 or count > 7:
        return "unknown"
    if count < 4:
        return "heavy"
    return _DEFENSIVE_PACKAGES[count]


def validateOffenseConstraints(roleCounts: Mapping[str, int]) -> Dict[str, Any]:
    """Validate hard NFL offensive alignment constraints on a role count map.

    Checks on full 11-player sets:
    - ``QB == 1``
    - ``OL in {5, 6}``
    - ``backfield <= 4`` (when ``backfield`` is provided)
    - ``line >= 7`` (when ``line`` is provided)
    - ``total <= 11``

    When ``total != 11``, cleanly abstains (``valid=False, abstain=True``) so
    incomplete or degraded tracking frames are never mislabeled as valid.

    Distinction: these checks operate on ``alignmentRole`` counts; they do not
    assert ``rosterPosition``, ``personnel``, or ``formation``.
    """
    violations: List[str] = []

    for key, val in roleCounts.items():
        if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
            violations.append(f"non-integer count for {key}: {val!r}")
        elif int(val) < 0:
            violations.append(f"negative count for {key}: {int(val)}")

    if "total" in roleCounts and isinstance(roleCounts["total"], (int, np.integer)) and not isinstance(roleCounts["total"], bool):
        total = int(roleCounts["total"])
    else:
        total = sum(
            int(v)
            for k, v in roleCounts.items()
            if k not in _OFFENSE_META_KEYS
            and isinstance(v, (int, np.integer))
            and not isinstance(v, bool)
        )

    qb = int(roleCounts.get("QB", 0)) if isinstance(roleCounts.get("QB", 0), (int, np.integer)) and not isinstance(roleCounts.get("QB", 0), bool) else -1
    ol = int(roleCounts.get("OL", 0)) if isinstance(roleCounts.get("OL", 0), (int, np.integer)) and not isinstance(roleCounts.get("OL", 0), bool) else -1

    line_raw = roleCounts.get("line", roleCounts.get("on_line"))
    backfield_raw = roleCounts.get("backfield")

    line_count: Optional[int] = (
        int(line_raw)
        if line_raw is not None and isinstance(line_raw, (int, np.integer)) and not isinstance(line_raw, bool)
        else None
    )
    backfield_count: Optional[int] = (
        int(backfield_raw)
        if backfield_raw is not None and isinstance(backfield_raw, (int, np.integer)) and not isinstance(backfield_raw, bool)
        else None
    )

    abstain = False
    if total > 11:
        violations.append(f"total exceeds 11: {total}")
    if total != 11:
        abstain = True
        violations.append(f"incomplete or non-standard player count: total={total} (expected 11)")

    if not abstain:
        if qb != 1:
            violations.append(f"QB must equal 1, got {qb}")
        if ol not in (5, 6):
            violations.append(f"OL must be in {{5, 6}}, got {ol}")
        if line_count is not None and line_count < 7:
            violations.append(f"line must be >= 7, got {line_count}")
        if backfield_count is not None and backfield_count > 4:
            violations.append(f"backfield must be <= 4, got {backfield_count}")
    else:
        # Still surface obvious hard violations on degraded inputs for diagnostics.
        if qb > 1:
            violations.append(f"QB must equal 1, got {qb}")
        if backfield_count is not None and backfield_count > 4:
            violations.append(f"backfield must be <= 4, got {backfield_count}")

    valid = (not abstain) and (len(violations) == 0)
    return {
        "valid": valid,
        "abstain": abstain,
        "total": total,
        "lineCount": line_count,
        "backfieldCount": backfield_count,
        "violations": violations,
        "caveat": ALIGNMENT_CAVEAT,
    }


def validateDefenseConstraints(roleCounts: Mapping[str, int]) -> Dict[str, Any]:
    """Validate hard NFL defensive count constraints and return package hint.

    Expects ``DL``, ``LB``, and ``DB`` integer counts summing to 11. When the
    total is not 11, cleanly abstains (``valid=False, abstain=True``).

    Distinction: validates coarse alignment/unit counts and maps ``DB`` count to
    a package hint via :func:`getDefensivePackage`. It does not infer exact
    ``formation`` coverage shells or player-level ``rosterPosition``.
    """
    violations: List[str] = []
    parsed: Dict[str, int] = {}

    for key in ("DL", "LB", "DB"):
        raw = roleCounts.get(key, 0)
        if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            violations.append(f"non-integer count for {key}: {raw!r}")
            parsed[key] = 0
        else:
            val = int(raw)
            if val < 0:
                violations.append(f"negative count for {key}: {val}")
            parsed[key] = val

    total = parsed["DL"] + parsed["LB"] + parsed["DB"]
    abstain = False
    if total != 11:
        abstain = True
        violations.append(f"defense total must equal 11, got {total}")

    db_valid = (
        "DB" in roleCounts
        and roleCounts["DB"] is not None
        and not isinstance(roleCounts["DB"], bool)
        and isinstance(roleCounts["DB"], (int, np.integer))
        and int(roleCounts["DB"]) >= 0
    )
    package = getDefensivePackage(int(roleCounts["DB"])) if db_valid else "unknown"

    valid = (not abstain) and (len(violations) == 0)
    return {
        "valid": valid,
        "abstain": abstain,
        "total": total,
        "counts": parsed,
        "package": package,
        "violations": violations,
        "caveat": ALIGNMENT_CAVEAT,
    }


def solveJointOffenseRoles(
    offPts: Sequence[Tuple[float, float]],
    losX: float = 0.0,
    lineDepthThreshold: float = 1.5,
) -> Dict[str, Any]:
    """Jointly assign constrained offensive alignment roles on 2D coordinates.

    Coordinates are in a ball-centered frame where ``x <= losX`` is behind the
    line of scrimmage and the offense faces ``+x``.

    Terminology note: outputs ``alignmentRole`` (``QB``, ``OL``, ``SKILL``, or
    ``UNKNOWN`` when abstaining) and ``zone`` (``on_line`` vs ``backfield``).
    This is strictly geometric alignment — ``rosterPosition``, ``personnel``
    (e.g., detached TE remains 12 personnel), and ``formation`` are separate.

    For a full 11-player frame, deterministically assigns:
    - 1 ``QB``: deepest behind-LOS player anchored near the lateral center.
    - 5 ``OL``: 5 closest-to-LOS central players from the remaining 10.
    - 5 ``SKILL``: remaining 5 players, tagged ``on_line`` vs ``backfield``
      using ``lineDepthThreshold`` while enforcing ``line >= 7`` and
      ``backfield <= 4`` so impossible outputs are never emitted.

    If ``len(offPts) != 11``, abstains cleanly with ``UNKNOWN`` roles.
    """
    n = len(offPts)
    if n != 11:
        roles = [
            {
                "index": i,
                "x": float(pt[0]),
                "y": float(pt[1]),
                "alignmentRole": "UNKNOWN",
                "zone": "unknown",
                "caveat": ALIGNMENT_CAVEAT,
            }
            for i, pt in enumerate(offPts)
        ]
        return {
            "roles": roles,
            "counts": {"QB": 0, "OL": 0, "SKILL": 0, "UNKNOWN": n},
            "valid": False,
            "abstain": True,
            "lineCount": 0,
            "backfieldCount": 0,
            "violations": [f"incomplete or non-standard player count: expected 11, got {n}"],
            "caveat": ALIGNMENT_CAVEAT,
        }

    pts = np.asarray(offPts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or not np.all(np.isfinite(pts)):
        roles = [
            {
                "index": i,
                "x": float(pt[0]) if len(pt) > 0 else float("nan"),
                "y": float(pt[1]) if len(pt) > 1 else float("nan"),
                "alignmentRole": "UNKNOWN",
                "zone": "unknown",
                "caveat": ALIGNMENT_CAVEAT,
            }
            for i, pt in enumerate(offPts)
        ]
        return {
            "roles": roles,
            "counts": {"QB": 0, "OL": 0, "SKILL": 0, "UNKNOWN": n},
            "valid": False,
            "abstain": True,
            "lineCount": 0,
            "backfieldCount": 0,
            "violations": ["invalid or non-finite offensive coordinates"],
            "caveat": ALIGNMENT_CAVEAT,
        }

    xs = pts[:, 0]
    ys = pts[:, 1]
    center_y = float(np.median(ys))

    # Step 1: Select exactly 1 QB (deepest behind LOS near lateral center).
    behind_mask = xs <= (losX + 1e-6)
    candidate_indices = np.flatnonzero(behind_mask) if np.any(behind_mask) else np.arange(n)

    def _qb_key(idx: int) -> Tuple[float, float, int]:
        depth = losX - xs[idx]
        lat_dist = abs(ys[idx] - center_y)
        # Higher depth and smaller lateral distance is better.
        score = depth - 0.5 * lat_dist
        return (-score, lat_dist, int(idx))

    qb_idx = min((int(i) for i in candidate_indices), key=_qb_key)

    # Step 2: Select exactly 5 OL from remaining 10 (closest to LOS & central).
    remaining = [i for i in range(n) if i != qb_idx]

    def _ol_key(idx: int) -> Tuple[float, float, int]:
        los_dist = abs(losX - xs[idx])
        lat_dist = abs(ys[idx] - center_y)
        return (los_dist + 0.35 * lat_dist, los_dist, int(idx))

    ol_indices = sorted(remaining, key=_ol_key)[:5]
    ol_set = set(ol_indices)

    # Step 3: Remaining 5 are SKILL.
    skill_indices = [i for i in remaining if i not in ol_set]

    # Step 4: Tag on_line vs backfield and guarantee line >= 7, backfield <= 4.
    zone_map: Dict[int, str] = {qb_idx: "backfield"}
    for i in ol_indices:
        zone_map[i] = "on_line"

    skill_on_line: List[int] = []
    skill_backfield: List[int] = []
    for i in skill_indices:
        if abs(losX - xs[i]) <= lineDepthThreshold:
            zone_map[i] = "on_line"
            skill_on_line.append(i)
        else:
            zone_map[i] = "backfield"
            skill_backfield.append(i)

    # Enforce hard NFL rule: at least 7 players on the line (so >= 2 SKILL on line).
    needed_on_line = 2 - len(skill_on_line)
    if needed_on_line > 0:
        skill_backfield_sorted = sorted(
            skill_backfield,
            key=lambda i: (abs(losX - xs[i]), -abs(ys[i] - center_y), int(i)),
        )
        for i in skill_backfield_sorted[:needed_on_line]:
            zone_map[i] = "on_line"

    roles: List[Dict[str, Any]] = []
    line_count = 0
    backfield_count = 0
    for i in range(n):
        if i == qb_idx:
            role = "QB"
        elif i in ol_set:
            role = "OL"
        else:
            role = "SKILL"
        zone = zone_map[i]
        if zone == "on_line":
            line_count += 1
        else:
            backfield_count += 1
        roles.append(
            {
                "index": i,
                "x": float(xs[i]),
                "y": float(ys[i]),
                "alignmentRole": role,
                "zone": zone,
                "caveat": ALIGNMENT_CAVEAT,
            }
        )

    counts = {"QB": 1, "OL": 5, "SKILL": 5}
    validation = validateOffenseConstraints(
        {
            "QB": counts["QB"],
            "OL": counts["OL"],
            "SKILL": counts["SKILL"],
            "line": line_count,
            "backfield": backfield_count,
        }
    )

    return {
        "roles": roles,
        "counts": counts,
        "valid": validation["valid"],
        "abstain": validation["abstain"],
        "lineCount": line_count,
        "backfieldCount": backfield_count,
        "violations": validation["violations"],
        "caveat": ALIGNMENT_CAVEAT,
    }
