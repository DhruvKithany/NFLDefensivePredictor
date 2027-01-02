"""Deterministic unit tests for src.pipeline.disguiseMotion."""

from __future__ import annotations

import pytest

from src.pipeline.disguiseMotion import (
    MOTION_CAVEAT,
    buildShownVsPlayedSchema,
    computeCornerCushionFeatures,
    computeMotionTellFeatures,
    computeSafetyShellDisguise,
)


def test_corner_cushion_press_and_leverage():
    # Field center is y=0.
    # Off 0 at (0, 10), Def 0 at (1.0, 9.0): cushion = sqrt(2) <= 2.0, losDepth = 1.0 <= 1.5 -> press, inside.
    # Off 1 at (0, -10), Def 1 at (1.2, -11.5): cushion = sqrt(1.44+2.25)=1.92 <= 2.0, losDepth = 1.2 <= 1.5 -> press, outside.
    # Off 2 at (0, 5), Def 2 at (6.0, 5.1): cushion = 6.0008, losDepth = 6.0 -> off, head-up.
    off_pts = [(0.0, 10.0), (0.0, -10.0), (0.0, 5.0)]
    def_pts = [(1.0, 9.0), (1.2, -11.5), (6.0, 5.1)]

    res = computeCornerCushionFeatures(off_pts, def_pts, losX=0.0)

    assert res["numOff"] == 3
    assert res["numDef"] == 3
    assert res["pressCount"] == 2
    assert res["avgCushion"] is not None

    d0, d1, d2 = res["defenders"]
    assert d0["nearestReceiverIndex"] == 0
    assert d0["pressFlag"] is True
    assert d0["leverage"] == "inside"

    assert d1["nearestReceiverIndex"] == 1
    assert d1["pressFlag"] is True
    assert d1["leverage"] == "outside"

    assert d2["nearestReceiverIndex"] == 2
    assert d2["pressFlag"] is False
    assert d2["leverage"] == "head-up"


def test_corner_cushion_accepts_dicts_and_nonzero_los():
    off_pts = [{"x": 20.0, "y": -8.0}]
    def_pts = [{"x": 21.0, "y": -7.2}]
    res = computeCornerCushionFeatures(off_pts, def_pts, losX=20.0)
    assert res["pressCount"] == 1
    assert res["defenders"][0]["losDepth"] == pytest.approx(1.0)
    assert res["defenders"][0]["leverage"] == "inside"


def test_corner_cushion_empty_inputs():
    r1 = computeCornerCushionFeatures([], [(1.0, 2.0)])
    assert r1["defenders"] == []
    assert r1["pressCount"] == 0
    assert r1["avgCushion"] is None

    r2 = computeCornerCushionFeatures([(0.0, 2.0)], [])
    assert r2["defenders"] == []
    assert r2["pressCount"] == 0
    assert r2["avgCushion"] is None


def test_safety_shell_mofo_two_high():
    def_pts = [(2.0, -5.0), (5.0, 0.0), (12.0, -7.5), (13.0, 7.5)]
    res = computeSafetyShellDisguise(def_pts, losX=0.0)
    assert res["shownShell"] == "Two-High"
    assert res["showNothingAmbiguous"] is False
    assert res["deepDefenderCount"] == 2
    assert res["depthDiff"] == pytest.approx(1.0)
    assert res["lateralSeparation"] == pytest.approx(15.0)


def test_safety_shell_mofc_single_high_two_deep():
    def_pts = [(3.0, -3.0), (9.0, -8.0), (14.5, 0.5)]
    res = computeSafetyShellDisguise(def_pts, losX=0.0)
    assert res["shownShell"] == "Single-High"
    assert res["showNothingAmbiguous"] is False
    assert res["deepDefenderCount"] == 2
    assert res["depthDiff"] == pytest.approx(5.5)


def test_safety_shell_single_deep_marks_ambiguous_flag():
    def_pts = [(4.0, -4.0), (5.0, 3.0), (14.0, 0.0)]
    res = computeSafetyShellDisguise(def_pts, losX=0.0)
    assert res["shownShell"] == "Single-High"
    assert res["deepDefenderCount"] == 1
    assert res["showNothingAmbiguous"] is True


def test_safety_shell_ambiguous_close_and_narrow():
    def_pts = [(4.0, 0.0), (11.0, -1.5), (11.5, 1.5)]
    res = computeSafetyShellDisguise(def_pts, losX=0.0)
    assert res["shownShell"] == "Ambiguous"
    assert res["showNothingAmbiguous"] is True


def test_safety_shell_empty_and_single():
    r_empty = computeSafetyShellDisguise([])
    assert r_empty["shownShell"] == "Unknown"
    assert r_empty["showNothingAmbiguous"] is True
    assert r_empty["depthDiff"] is None

    r_one = computeSafetyShellDisguise([(12.0, 0.0)])
    assert r_one["shownShell"] == "Unknown"
    assert r_one["showNothingAmbiguous"] is True
    assert r_one["deepestDepth"] == pytest.approx(12.0)


def test_motion_tell_man_shadow_cross_center():
    pre_off = [(0.0, -6.0), (0.0, 12.0)]
    post_off = [(0.0, 4.0), (0.0, 12.0)]
    pre_def = [(2.0, -6.0), (5.0, 12.0)]
    post_def = [(2.0, 4.0), (5.0, 12.0)]

    res = computeMotionTellFeatures(pre_off, post_off, pre_def, post_def)
    assert res["maxOffLateralDisplacement"] == pytest.approx(10.0)
    assert res["moverIndex"] == 0
    assert res["crossCenterFlag"] is True
    assert res["nearestDefenderSwitchCount"] == 0
    assert res["followingRatio"] == pytest.approx(1.0)
    assert res["assignmentEntropyProxy"] < 0.1
    assert res["caveat"] == MOTION_CAVEAT


def test_motion_tell_zone_pass_off_switch_count():
    pre_off = [(0.0, -5.0), (0.0, 10.0)]
    post_off = [(0.0, 8.0), (0.0, 10.0)]
    pre_def = [(2.0, -5.0), (2.0, 8.0)]
    post_def = [(2.0, -5.0), (2.0, 8.0)]

    res = computeMotionTellFeatures(pre_off, post_off, pre_def, post_def)
    assert res["crossCenterFlag"] is True
    assert res["nearestDefenderSwitchCount"] == 1
    assert res["followingRatio"] == pytest.approx(0.0)
    assert res["assignmentEntropyProxy"] == pytest.approx(1.0, abs=1e-3)
    assert res["caveat"] == MOTION_CAVEAT


def test_motion_tell_empty_inputs():
    res = computeMotionTellFeatures([], [], [(1.0, 1.0)], [(1.0, 1.0)])
    assert res["maxOffLateralDisplacement"] == 0.0
    assert res["moverIndex"] is None
    assert res["crossCenterFlag"] is False
    assert res["nearestDefenderSwitchCount"] == 0
    assert res["followingRatio"] == 0.0
    assert res["assignmentEntropyProxy"] is None
    assert res["caveat"] == MOTION_CAVEAT


def test_shown_vs_played_schema_keys():
    schema = buildShownVsPlayedSchema()
    assert "shownShell" in schema["fields"]
    assert "playedShell" in schema["fields"]
    assert "rotationClass" in schema["fields"]
    assert "temporalCheckpoints" in schema["fields"]

    assert schema["rotationClass"] == [
        "none",
        "two-one",
        "one-two",
        "press-bail",
        "cloud",
        "robber",
        "other",
    ]
    assert schema["temporalCheckpoints"] == [
        "line-set",
        "pre-motion",
        "post-motion",
        "snap",
        "snap+0.5s",
        "snap+1.0s",
    ]
    assert schema["constraints"]["motionCaveat"] == MOTION_CAVEAT
