"""Unit tests for detector registry and SHA-256 enforcement (src/detector/registry.py)."""

import hashlib
import pytest

from src.detector.registry import (
  DetectorProfile,
  DetectorWeightsMismatch,
  load_detector_profile,
  validate_registry_entry,
  verify_weights_sha256,
)


def _valid_entry(sha256_hex: str) -> dict:
  return {
    "checkpointId": "helmet_setb_v1",
    "sha256": sha256_hex,
    "init": "yolov8n.pt",
    "dataset": "kaggle-set-b-helmets",
    "classes": {0: "helmet"},
    "license": "AGPL-3.0 (Ultralytics)",
    "weightsRedistribution": False,
  }


def test_verify_weights_sha256_match_and_mismatch(tmp_path):
  weights = tmp_path / "model.pt"
  payload = b"deterministic-weights-payload"
  weights.write_bytes(payload)
  expected = hashlib.sha256(payload).hexdigest()

  assert verify_weights_sha256(weights, expected.upper()) == expected

  bad_sha = "0" * 64
  with pytest.raises(DetectorWeightsMismatch):
    verify_weights_sha256(weights, bad_sha)


def test_verify_weights_sha256_missing_raises_file_not_found_no_fallback(tmp_path):
  missing = tmp_path / "does_not_exist.pt"
  with pytest.raises(FileNotFoundError):
    verify_weights_sha256(missing, "a" * 64)


def test_validate_registry_entry_required_fields_and_hex():
  good_sha = "a1b2c3d4" * 8
  normalized = validate_registry_entry(_valid_entry(good_sha.upper()))
  assert normalized["sha256"] == good_sha
  assert normalized["classes"] == {0: "helmet"}

  missing_field = _valid_entry(good_sha)
  del missing_field["license"]
  with pytest.raises(ValueError, match="license"):
    validate_registry_entry(missing_field)

  bad_hex = _valid_entry("not-a-valid-sha256")
  with pytest.raises(ValueError, match="sha256"):
    validate_registry_entry(bad_hex)


def test_load_detector_profile_valid_and_missing():
  good_sha = "f" * 64
  cfg = {
    "detector": {
      "activeProfile": "gridiron_b0",
      "profiles": {
        "gridiron_b0": {
          "checkpointId": "gridiron_b0",
          "weightsPath": "models/gridiron_yolov8.pt",
          "sha256": good_sha,
          "runtime": "ultralytics",
          "imgsz": 1280,
          "conf": 0.16,
          "nmsIou": 0.62,
          "tileMode": "off",
          "classes": {0: "defense", 3: "ref"},
          "allowBroadcast": True,
        }
      },
    }
  }
  profile = load_detector_profile(cfg)
  assert isinstance(profile, DetectorProfile)
  assert profile.checkpoint_id == "gridiron_b0"
  assert profile.weights_sha256 == good_sha
  assert profile.imgsz == 1280
  assert profile.classes == {0: "defense", 3: "ref"}
  assert profile.allow_broadcast is True

  with pytest.raises(KeyError):
    load_detector_profile(cfg, profile_name="nonexistent_profile")


def test_load_detector_profile_blocks_broadcast_when_disallowed():
  cfg = {
    "detectors": {
      "setA_b3": {
        "checkpointId": "setA_b3",
        "weightsPath": "models/setA_detector.pt",
        "sha256": "1" * 64,
        "runtime": "ultralytics",
        "imgsz": 480,
        "conf": 0.25,
        "nmsIou": 0.55,
        "tileMode": "off",
        "classes": {0: "offense", 1: "defense"},
        "allowBroadcast": False,
      }
    }
  }
  # Allowed when explicitly non-broadcast (synthetic).
  synth_profile = load_detector_profile(cfg, profile_name="setA_b3", is_broadcast=False)
  assert synth_profile.allow_broadcast is False

  # Refused when invoked with is_broadcast=True.
  with pytest.raises(ValueError, match="broadcast"):
    load_detector_profile(cfg, profile_name="setA_b3", is_broadcast=True)
