"""Deterministic unit tests for src/pipeline/roleConstraints.py."""

from src.pipeline.roleConstraints import (
    ALIGNMENT_CAVEAT,
    getDefensivePackage,
    solveJointOffenseRoles,
    validateDefenseConstraints,
    validateOffenseConstraints,
)


def _standard_11_offense():
    """Return a clean 11-player offensive formation facing +x with LOS at x=0.

    - 5 OL along the line near y = -4..4
    - 1 QB in shotgun at (-4.5, 0.0)
    - 1 RB beside QB at (-4.5, -2.0)
    - 2 outside WR on the line at (-0.5, -16.0) and (-0.5, 16.0)
    - 1 TE on the line at (-0.5, 6.0)
    - 1 slot WR off the line at (-2.0, -10.0)
    """
    return [
        (-0.2, -4.0),   # LT
        (-0.3, -2.0),   # LG
        (0.0, 0.0),     # C
        (-0.3, 2.0),    # RG
        (-0.2, 4.0),    # RT
        (-4.5, 0.0),    # QB
        (-4.5, -2.0),   # RB
        (-0.5, -16.0),  # WR (on line)
        (-0.5, 16.0),   # WR (on line)
        (-0.5, 6.0),    # TE (on line)
        (-2.0, -10.0),  # Slot WR (off line)
    ]


def test_solve_joint_offense_valid_11_players():
    res = solveJointOffenseRoles(_standard_11_offense(), losX=0.0)

    assert res["valid"] is True
    assert res["abstain"] is False
    assert res["violations"] == []
    assert res["counts"] == {"QB": 1, "OL": 5, "SKILL": 5}
    assert res["lineCount"] >= 7
    assert res["backfieldCount"] <= 4
    assert res["lineCount"] + res["backfieldCount"] == 11
    assert res["caveat"] == ALIGNMENT_CAVEAT

    # Verify center QB and 5 OL indices match expected geometry.
    role_by_idx = {r["index"]: r for r in res["roles"]}
    assert role_by_idx[5]["alignmentRole"] == "QB"
    assert role_by_idx[5]["zone"] == "backfield"
    for ol_idx in range(5):
        assert role_by_idx[ol_idx]["alignmentRole"] == "OL"
        assert role_by_idx[ol_idx]["zone"] == "on_line"


def test_solve_joint_offense_promotes_line_when_all_skill_deep():
    # Even if every SKILL player appears slightly deeper than lineDepthThreshold,
    # joint solver guarantees line >= 7 and backfield <= 4.
    pts = [
        (-0.2, -4.0),
        (-0.2, -2.0),
        (0.0, 0.0),
        (-0.2, 2.0),
        (-0.2, 4.0),
        (-5.0, 0.0),    # QB
        (-4.5, -2.0),   # RB
        (-2.1, -15.0),  # WR1
        (-2.2, 15.0),   # WR2
        (-2.0, 6.0),    # TE
        (-3.0, -10.0),  # WR3
    ]
    res = solveJointOffenseRoles(pts, losX=0.0, lineDepthThreshold=1.5)

    assert res["valid"] is True
    assert res["abstain"] is False
    assert res["counts"]["QB"] == 1
    assert res["counts"]["OL"] == 5
    assert res["lineCount"] == 7
    assert res["backfieldCount"] == 4


def test_solve_joint_offense_incomplete_abstains():
    pts = _standard_11_offense()[:8]
    res = solveJointOffenseRoles(pts, losX=0.0)

    assert res["valid"] is False
    assert res["abstain"] is True
    assert res["counts"]["UNKNOWN"] == 8
    assert all(r["alignmentRole"] == "UNKNOWN" for r in res["roles"])
    assert len(res["violations"]) >= 1


def test_validate_offense_constraints_valid_and_invalid():
    ok = validateOffenseConstraints({"QB": 1, "OL": 5, "SKILL": 5, "line": 7, "backfield": 4})
    assert ok["valid"] is True
    assert ok["abstain"] is False
    assert ok["violations"] == []

    # Invalid QB=2
    bad_qb = validateOffenseConstraints({"QB": 2, "OL": 5, "SKILL": 4, "line": 7, "backfield": 4})
    assert bad_qb["valid"] is False
    assert bad_qb["abstain"] is False
    assert any("QB" in v for v in bad_qb["violations"])

    # Invalid OL=3
    bad_ol = validateOffenseConstraints({"QB": 1, "OL": 3, "SKILL": 7, "line": 7, "backfield": 4})
    assert bad_ol["valid"] is False
    assert bad_ol["abstain"] is False
    assert any("OL" in v for v in bad_ol["violations"])

    # Invalid backfield=5
    bad_bf = validateOffenseConstraints({"QB": 1, "OL": 5, "SKILL": 5, "line": 6, "backfield": 5})
    assert bad_bf["valid"] is False
    assert bad_bf["abstain"] is False
    assert any("backfield" in v for v in bad_bf["violations"])
    assert any("line" in v for v in bad_bf["violations"])

    # Incomplete frame (total=8) abstains cleanly
    inc = validateOffenseConstraints({"QB": 1, "OL": 5, "SKILL": 2})
    assert inc["valid"] is False
    assert inc["abstain"] is True
    assert inc["total"] == 8


def test_get_defensive_package_mapping():
    assert getDefensivePackage(4) == "base"
    assert getDefensivePackage(5) == "nickel"
    assert getDefensivePackage(6) == "dime"
    assert getDefensivePackage(7) == "quarter"
    assert getDefensivePackage(3) == "heavy"
    assert getDefensivePackage(0) == "heavy"
    assert getDefensivePackage(None) == "unknown"
    assert getDefensivePackage(-1) == "unknown"
    assert getDefensivePackage(8) == "unknown"
    assert getDefensivePackage(True) == "unknown"


def test_validate_defense_constraints():
    nickel = validateDefenseConstraints({"DL": 4, "LB": 2, "DB": 5})
    assert nickel["valid"] is True
    assert nickel["abstain"] is False
    assert nickel["total"] == 11
    assert nickel["package"] == "nickel"
    assert nickel["violations"] == []

    incomplete = validateDefenseConstraints({"DL": 4, "LB": 2, "DB": 4})
    assert incomplete["valid"] is False
    assert incomplete["abstain"] is True
    assert incomplete["total"] == 10
    assert incomplete["package"] == "base"

    negative = validateDefenseConstraints({"DL": 4, "LB": -1, "DB": 8})
    assert negative["valid"] is False
    assert negative["abstain"] is False
    assert negative["package"] == "unknown"
    assert any("negative" in v for v in negative["violations"])
