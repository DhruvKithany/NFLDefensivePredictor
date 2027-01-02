"""Tests for src/syntheticManifest.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.syntheticManifest import (  # noqa: E402
    ABLATION_ARMS,
    CAMERA_HEIGHT_BANDS,
    FORMATION_FAMILIES,
    LIGHTING_PRESETS,
    OCCLUSION_PRESETS,
    TURF_WEAR_PRESETS,
    buildSyntheticManifest,
    checkNoLeakageByTemplate,
    saveManifest,
)

REQUIRED_KEYS = {
    "sampleId",
    "seed",
    "split",
    "templateGameId",
    "cameraHeightBand",
    "lightingPreset",
    "turfWear",
    "overlayMaskFlag",
    "formationFamily",
    "occlusionPreset",
    "ablationArm",
    "synthetic",
    "licenseTag",
}

EXPECTED_ARMS = {
    "real_only",
    "procedural_only",
    "pretrain_then_real",
    "mixed_1_1",
    "mixed_3_1",
    "mixed_10_1",
    "copy_paste_mixed",
    "diffusion_gated",
}


def test_deterministic_same_seed() -> None:
    first = buildSyntheticManifest(nSamples=200, seed=42, arm="procedural_only")
    second = buildSyntheticManifest(nSamples=200, seed=42, arm="procedural_only")
    assert first == second


def test_different_seeds_differ() -> None:
    first = buildSyntheticManifest(nSamples=200, seed=42, arm="procedural_only")
    second = buildSyntheticManifest(nSamples=200, seed=99, arm="procedural_only")
    assert first != second
    assert [r["seed"] for r in first] != [r["seed"] for r in second]


def test_5000_record_schema_completeness() -> None:
    manifest = buildSyntheticManifest(nSamples=5000, seed=42, arm="mixed_3_1")
    assert len(manifest) == 5000

    splitsSeen = set()
    for record in manifest:
        assert set(record.keys()) == REQUIRED_KEYS
        assert isinstance(record["sampleId"], str) and record["sampleId"]
        assert isinstance(record["seed"], int)
        assert record["split"] in {"train", "val", "test"}
        splitsSeen.add(record["split"])
        assert isinstance(record["templateGameId"], str) and record["templateGameId"]
        assert record["cameraHeightBand"] in CAMERA_HEIGHT_BANDS
        assert record["lightingPreset"] in LIGHTING_PRESETS
        assert record["turfWear"] in TURF_WEAR_PRESETS
        assert isinstance(record["overlayMaskFlag"], bool)
        assert record["formationFamily"] in FORMATION_FAMILIES
        assert record["occlusionPreset"] in OCCLUSION_PRESETS
        assert record["ablationArm"] == "mixed_3_1"
        assert record["synthetic"] is True
        assert record["licenseTag"] == "procedural_self_owned"

    assert splitsSeen == {"train", "val", "test"}


def test_no_leakage_by_template_passes_and_detects_overlap() -> None:
    manifest = buildSyntheticManifest(nSamples=5000, seed=42, arm="procedural_only")
    passed, details = checkNoLeakageByTemplate(manifest)
    assert passed is True
    assert details["overlapCount"] == 0
    assert details["overlappingTemplates"] == {}
    assert details["totalSamples"] == 5000

    # Inject a deliberate cross-split template leak and verify detection.
    leaked = [dict(r) for r in manifest[:2]]
    leaked[0]["split"] = "train"
    leaked[1]["split"] = "val"
    leaked[1]["templateGameId"] = leaked[0]["templateGameId"]

    leakedPassed, leakedDetails = checkNoLeakageByTemplate(leaked)
    assert leakedPassed is False
    assert leakedDetails["overlapCount"] == 1
    assert leaked[0]["templateGameId"] in leakedDetails["overlappingTemplates"]


def test_ablation_arms_validation() -> None:
    assert set(ABLATION_ARMS) == EXPECTED_ARMS
    for arm in ABLATION_ARMS:
        sample = buildSyntheticManifest(nSamples=10, seed=7, arm=arm)
        assert len(sample) == 10
        assert all(r["ablationArm"] == arm for r in sample)

    with pytest.raises(ValueError, match="Invalid ablation arm"):
        buildSyntheticManifest(nSamples=10, seed=7, arm="unknown_arm")


def test_save_manifest_round_trip(tmp_path: Path) -> None:
    outPath = tmp_path / "nested" / "manifest_5000.json"
    written = saveManifest(outPath, nSamples=250, seed=123, arm="copy_paste_mixed")
    assert outPath.exists()

    loaded = json.loads(outPath.read_text(encoding="utf-8"))
    assert loaded == written
    assert loaded["metadata"]["nSamples"] == 250
    assert loaded["metadata"]["seed"] == 123
    assert loaded["metadata"]["arm"] == "copy_paste_mixed"
    assert loaded["metadata"]["synthetic"] is True
    assert loaded["metadata"]["licenseTag"] == "procedural_self_owned"
    assert loaded["leakageCheck"]["passed"] is True
    assert loaded["leakageCheck"]["details"]["overlapCount"] == 0
    assert sum(loaded["summary"]["bySplit"].values()) == 250
    assert len(loaded["samples"]) == 250
