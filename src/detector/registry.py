"""Detector model registry, SHA-256 verification, and profile loading."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any, Mapping

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")

_REQUIRED_REGISTRY_FIELDS = (
  "checkpointId",
  "sha256",
  "init",
  "dataset",
  "classes",
  "license",
  "weightsRedistribution",
)

BUILTIN_DETECTOR_PROFILES: dict[str, dict[str, Any]] = {
  "gridiron_b0": {
    "checkpointId": "gridiron_b0",
    "weightsPath": "models/gridiron_yolov8.pt",
    "sha256": "91e595278110e652f785247ca0a05c1bda05961970b43c466f7e86b5b90b9622",
    "runtime": "ultralytics",
    "init": "gridiron_yolov8.pt (external pretrained)",
    "dataset": "gridiron-broadcast-player-roles",
    "imgsz": 1280,
    "conf": 0.16,
    "nmsIou": 0.62,
    "tileMode": "off",
    "classes": {
      0: "defense",
      1: "oline",
      2: "qb",
      3: "ref",
      4: "running_back",
      5: "tight_end",
      6: "wide_receiver",
    },
    "allowBroadcast": True,
    "license": "AGPL-3.0 (Ultralytics runtime) / local benchmark only",
    "weightsRedistribution": False,
  },
  "setA_b3": {
    "checkpointId": "setA_b3",
    "weightsPath": "models/setA_detector.pt",
    "sha256": "1bfec06e94f3bdd89b1a5d6e385704440dd893552bb866f309df62f7c98e94cf",
    "runtime": "ultralytics",
    "init": "yolov8n.pt fine-tuned on synthetic Set A",
    "dataset": "synthetic-setA",
    "imgsz": 480,
    "conf": 0.25,
    "nmsIou": 0.55,
    "tileMode": "off",
    "classes": {0: "offense", 1: "defense"},
    "allowBroadcast": False,
    "license": "AGPL-3.0 (Ultralytics runtime) / internal synthetic",
    "weightsRedistribution": False,
  },
  "coco_b4": {
    "checkpointId": "coco_b4",
    "weightsPath": "yolov8n.pt",
    "sha256": "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
    "runtime": "ultralytics",
    "init": "yolov8n.pt (COCO pretrained)",
    "dataset": "coco-80",
    "imgsz": 1280,
    "conf": 0.25,
    "nmsIou": 0.55,
    "tileMode": "off",
    "classes": {0: "person"},
    "allowBroadcast": True,
    "license": "AGPL-3.0 (Ultralytics)",
    "weightsRedistribution": False,
  },
}


class DetectorWeightsMismatch(RuntimeError):
  """Raised when detector weights SHA-256 does not match the pinned checksum."""


@dataclass(frozen=True)
class DetectorProfile:
  """Validated runtime configuration for a detector checkpoint."""

  checkpoint_id: str
  weights_path: str
  weights_sha256: str
  runtime: str
  imgsz: int
  conf: float
  nms_iou: float
  tile_mode: str
  classes: dict[int, str]
  allow_broadcast: bool


def compute_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
  """Compute lowercase hex SHA-256 digest of a file."""
  file_path = Path(path)
  if not file_path.is_file():
    raise FileNotFoundError(f"Detector weights file not found: {file_path}")
  digest = hashlib.sha256()
  with file_path.open("rb") as handle:
    while True:
      chunk = handle.read(chunk_size)
      if not chunk:
        break
      digest.update(chunk)
  return digest.hexdigest().lower()


def verify_weights_sha256(path: str | Path, expected_sha256: str) -> str:
  """Verify file exists and matches expected 64-hex SHA-256 checksum.

  Never falls back to another checkpoint.
  """
  file_path = Path(path)
  if not file_path.is_file():
    raise FileNotFoundError(f"Detector weights file missing (no fallback allowed): {file_path}")
  if not isinstance(expected_sha256, str) or not _SHA256_RE.match(expected_sha256.strip()):
    raise ValueError(f"expected_sha256 must be a 64-character hex string, got: {expected_sha256!r}")

  expected = expected_sha256.strip().lower()
  actual = compute_sha256(file_path)
  if actual != expected:
    raise DetectorWeightsMismatch(
      f"SHA-256 mismatch for {file_path}: expected {expected}, got {actual}."
    )
  return actual


def _normalize_classes(raw_classes: Any) -> dict[int, str]:
  if not isinstance(raw_classes, Mapping) or not raw_classes:
    raise ValueError("'classes' must be a non-empty mapping of class_id -> class_name.")
  normalized: dict[int, str] = {}
  for raw_k, raw_v in raw_classes.items():
    try:
      cid = int(raw_k)
    except (TypeError, ValueError) as exc:
      raise ValueError(f"Invalid class id {raw_k!r}; expected integer.") from exc
    if not isinstance(raw_v, str) or not raw_v.strip():
      raise ValueError(f"Invalid class name {raw_v!r} for class id {cid}.")
    normalized[cid] = raw_v.strip()
  return dict(sorted(normalized.items()))


def validate_registry_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
  """Validate required metadata fields on a model registry entry."""
  if not isinstance(entry, Mapping):
    raise ValueError("Registry entry must be a mapping.")

  errors: list[str] = []
  for field_name in _REQUIRED_REGISTRY_FIELDS:
    if field_name not in entry or entry[field_name] is None:
      errors.append(f"missing required field '{field_name}'")

  if errors:
    raise ValueError("Invalid registry entry: " + "; ".join(errors))

  for str_field in ("checkpointId", "init", "dataset", "license"):
    val = entry[str_field]
    if not isinstance(val, str) or not val.strip():
      errors.append(f"field '{str_field}' must be a non-empty string")

  sha = entry["sha256"]
  if not isinstance(sha, str) or not _SHA256_RE.match(sha.strip()):
    errors.append("field 'sha256' must be a 64-character hex string")

  normalized_classes: dict[int, str] = {}
  try:
    normalized_classes = _normalize_classes(entry["classes"])
  except ValueError as exc:
    errors.append(str(exc))

  redist = entry["weightsRedistribution"]
  if not isinstance(redist, bool) and not (isinstance(redist, str) and redist.strip()):
    errors.append("field 'weightsRedistribution' must be a boolean or non-empty string")

  if errors:
    raise ValueError("Invalid registry entry: " + "; ".join(errors))

  out = dict(entry)
  out["checkpointId"] = entry["checkpointId"].strip()
  out["sha256"] = entry["sha256"].strip().lower()
  out["init"] = entry["init"].strip()
  out["dataset"] = entry["dataset"].strip()
  out["license"] = entry["license"].strip()
  out["classes"] = normalized_classes
  return out


def _get_field(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
  for key in keys:
    if key in mapping and mapping[key] is not None:
      return mapping[key]
  return default


def load_detector_profile(
  config: Mapping[str, Any],
  profile_name: str | None = None,
  is_broadcast: bool = False,
  verify_weights: bool = False,
) -> DetectorProfile:
  """Load and validate a DetectorProfile from config.

  Raises ValueError if allow_broadcast is False and is_broadcast is True.
  """
  if not isinstance(config, Mapping):
    raise ValueError("config must be a mapping.")

  profiles_map: Mapping[str, Any] | None = None
  default_name: str | None = None

  if isinstance(config.get("detector"), Mapping):
    det_cfg = config["detector"]
    if isinstance(det_cfg.get("profiles"), Mapping):
      profiles_map = det_cfg["profiles"]
    default_name = _get_field(det_cfg, "activeProfile", "defaultProfile", "profile")
  elif isinstance(config.get("detectors"), Mapping):
    profiles_map = config["detectors"]
  elif isinstance(config.get("profiles"), Mapping):
    profiles_map = config["profiles"]

  raw_profile: Mapping[str, Any]
  if profiles_map is not None:
    chosen_name = profile_name if profile_name is not None else default_name
    if chosen_name is None:
      raise ValueError("profile_name is required when config contains multiple profiles.")
    if chosen_name not in profiles_map:
      raise KeyError(f"Detector profile '{chosen_name}' not found in config.")
    raw_profile = profiles_map[chosen_name]
    if not isinstance(raw_profile, Mapping):
      raise ValueError(f"Detector profile '{chosen_name}' must be a mapping.")
  elif profile_name is not None:
    raise KeyError(f"Detector profile '{profile_name}' not found in config.")
  else:
    raw_profile = config

  checkpoint_id = _get_field(raw_profile, "checkpoint_id", "checkpointId", default=profile_name)
  if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
    raise ValueError("Detector profile missing non-empty 'checkpoint_id'/'checkpointId'.")

  weights_path = _get_field(raw_profile, "weights_path", "weightsPath")
  if not isinstance(weights_path, str) or not weights_path.strip():
    raise ValueError(f"Detector profile '{checkpoint_id}' missing 'weights_path'/'weightsPath'.")

  weights_sha256 = _get_field(raw_profile, "weights_sha256", "weightsSha256", "sha256")
  if not isinstance(weights_sha256, str) or not _SHA256_RE.match(weights_sha256.strip()):
    raise ValueError(
      f"Detector profile '{checkpoint_id}' must provide a 64-hex 'weights_sha256'/'sha256'."
    )

  runtime = str(_get_field(raw_profile, "runtime", default="ultralytics")).strip()
  imgsz = int(_get_field(raw_profile, "imgsz", default=640))
  conf = float(_get_field(raw_profile, "conf", default=0.25))
  nms_iou = float(_get_field(raw_profile, "nms_iou", "nmsIou", default=0.55))
  tile_mode = str(_get_field(raw_profile, "tile_mode", "tileMode", default="off")).strip()
  classes = _normalize_classes(_get_field(raw_profile, "classes"))
  allow_broadcast = bool(_get_field(raw_profile, "allow_broadcast", "allowBroadcast", default=True))

  if is_broadcast and not allow_broadcast:
    raise ValueError(
      f"Detector profile '{checkpoint_id}' is not allowed on broadcast frames (allow_broadcast=False)."
    )

  profile = DetectorProfile(
    checkpoint_id=checkpoint_id.strip(),
    weights_path=weights_path.strip(),
    weights_sha256=weights_sha256.strip().lower(),
    runtime=runtime,
    imgsz=imgsz,
    conf=conf,
    nms_iou=nms_iou,
    tile_mode=tile_mode,
    classes=classes,
    allow_broadcast=allow_broadcast,
  )

  if verify_weights:
    verify_weights_sha256(profile.weights_path, profile.weights_sha256)

  return profile
