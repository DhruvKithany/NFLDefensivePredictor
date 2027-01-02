"""Reproducible CLI benchmark harness for NFLDefensivePredictor detectors.

Supports:
  - Track H (geometry-mismatched diagnostic): helmet labels vs body-box detectors
    (gridiron_b0, setA_b3, coco_b4)
  - Standard helmet detection evaluation: helmet_setb arm

Enforces locked-test acknowledgement and logs touches to
reports/detector/locked_test_touches.log.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence
import yaml

from src.detector.metrics import (
  compute_center_inside_rate,
  compute_count_metrics,
  compute_detection_metrics,
  compute_small_box_metrics,
  compute_team_metrics,
)
from src.detector.registry import (
  BUILTIN_DETECTOR_PROFILES,
  compute_sha256,
  load_detector_profile,
  verify_weights_sha256,
)

LOCKED_TEST_LOG_PATH = Path("reports/detector/locked_test_touches.log")
DEFAULT_SET_B_HELMET_ROOT = Path("data/processed/kaggle_set_b/helmet_stills_yolo")
SUPPORTED_ARMS = ("gridiron_b0", "setA_b3", "coco_b4", "helmet_setb")
LOCKED_SPLITS = frozenset({"test", "test_gold"})
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _utc_now_iso() -> str:
  return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _sha256_bytes(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest().lower()


def _git_info() -> dict[str, Any]:
  def _run(args: Sequence[str]) -> str:
    try:
      out = subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True)
      return out.strip()
    except (subprocess.SubprocessError, OSError):
      return "unknown"

  commit = _run(["git", "rev-parse", "HEAD"])
  branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
  status = _run(["git", "status", "--porcelain"])
  return {
    "gitCommit": commit,
    "gitBranch": branch,
    "gitDirty": (status != "" and status != "unknown"),
  }


def _package_versions() -> dict[str, str]:
  pkgs = (
    "numpy",
    "pandas",
    "opencv-python",
    "pillow",
    "ultralytics",
    "torch",
    "lightgbm",
    "scikit-learn",
    "scipy",
    "pyyaml",
  )
  versions: dict[str, str] = {"python": sys.version.split()[0]}
  for name in pkgs:
    try:
      versions[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
      versions[name] = "not_installed"
  return versions


def _append_locked_test_touch(
  split: str,
  arm: str,
  checkpoint_sha256: str,
  operator: str,
  log_path: Path = LOCKED_TEST_LOG_PATH,
) -> None:
  log_path.parent.mkdir(parents=True, exist_ok=True)
  line = (
    f"{_utc_now_iso()} split={split} arm={arm} "
    f"checkpoint_sha256={checkpoint_sha256} operator={operator}\n"
  )
  with log_path.open("a", encoding="utf-8") as handle:
    handle.write(line)


def _normalize_split_aliases(split: str) -> tuple[str, ...]:
  s = split.strip().lower()
  if s in ("test", "test_gold"):
    return ("test_gold", "test")
  return (s,)


def _yolo_label_to_xyxy(
  label_path: Path,
  img_w: int,
  img_h: int,
) -> list[dict[str, Any]]:
  if not label_path.is_file():
    return []
  boxes: list[dict[str, Any]] = []
  with label_path.open("r", encoding="utf-8") as handle:
    for line in handle:
      parts = line.strip().split()
      if len(parts) < 5:
        continue
      cls_id = int(float(parts[0]))
      xc, yc, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
      x1 = (xc - bw * 0.5) * img_w
      y1 = (yc - bh * 0.5) * img_h
      x2 = (xc + bw * 0.5) * img_w
      y2 = (yc + bh * 0.5) * img_h
      boxes.append(
        {
          "box": [x1, y1, x2, y2],
          "class_id": cls_id,
          "class_name": "helmet" if cls_id == 0 else str(cls_id),
        }
      )
  return boxes


def _image_path_to_label_path(image_path: Path) -> Path:
  parts = list(image_path.parts)
  for idx in range(len(parts) - 1, -1, -1):
    if parts[idx].lower() == "images":
      parts[idx] = "labels"
      return Path(*parts).with_suffix(".txt")
  return image_path.parent.parent / "labels" / image_path.with_suffix(".txt").name


def _load_records_from_dataset_yaml(
  dataset_yaml: Path,
  split: str,
) -> tuple[list[dict[str, Any]], str]:
  with dataset_yaml.open("r", encoding="utf-8") as handle:
    ds = yaml.safe_load(handle)
  if not isinstance(ds, Mapping):
    raise ValueError(f"Dataset YAML must be a mapping: {dataset_yaml}")

  base_dir = Path(ds["path"]) if ds.get("path") else dataset_yaml.parent
  if not base_dir.is_absolute():
    base_dir = (dataset_yaml.parent / base_dir).resolve()

  rel_split = None
  for alias in _normalize_split_aliases(split):
    if alias in ds and ds[alias]:
      rel_split = str(ds[alias])
      break
  if rel_split is None:
    raise ValueError(f"Split '{split}' not found in {dataset_yaml}.")

  img_dir = Path(rel_split)
  if not img_dir.is_absolute():
    img_dir = base_dir / img_dir
  if not img_dir.is_dir():
    raise FileNotFoundError(f"Images directory not found for split '{split}': {img_dir}")

  image_paths = sorted(
    p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
  )
  records: list[dict[str, Any]] = []
  hash_payload: list[str] = [f"yaml={compute_sha256(dataset_yaml)}"]
  for img_path in image_paths:
    label_path = _image_path_to_label_path(img_path)
    stem = img_path.stem
    game_id = stem.split("_")[0] if "_" in stem else stem
    records.append(
      {
        "frame_id": stem,
        "group_id": game_id,
        "image_path": img_path,
        "label_path": label_path,
      }
    )
    hash_payload.append(f"{img_path.name}:{label_path.exists()}")

  manifest_hash = _sha256_bytes("\n".join(hash_payload).encode("utf-8"))
  return records, manifest_hash


def _load_records_from_split_manifest(
  manifest_path: Path,
  split: str,
  data_root: Path = DEFAULT_SET_B_HELMET_ROOT,
) -> tuple[list[dict[str, Any]], str]:
  if not manifest_path.is_file():
    raise FileNotFoundError(f"Split manifest not found: {manifest_path}")

  aliases = set(_normalize_split_aliases(split))
  records: list[dict[str, Any]] = []
  with manifest_path.open("r", encoding="utf-8") as handle:
    for line in handle:
      raw = line.strip()
      if not raw:
        continue
      row = json.loads(raw)
      row_split = str(row.get("split", "")).strip().lower()
      if row_split not in aliases:
        continue

      raw_img = row.get("image_path") or row.get("imagePath") or row.get("yolo_image_path")
      raw_lbl = row.get("label_path") or row.get("labelPath") or row.get("yolo_label_path")
      proc_img = row.get("processed_filename")
      proc_lbl = row.get("label_filename")
      frame_id = str(row.get("frame_id") or row.get("frameId") or row.get("image_id") or row.get("stem") or "")
      group_id = str(row.get("group_id") or row.get("group_key") or row.get("game_key") or row.get("gameKey") or frame_id)

      if raw_img:
        img_path = Path(str(raw_img))
      elif proc_img:
        img_path = data_root / "images" / row_split / str(proc_img)
      else:
        split_dir = data_root / "images" / row_split
        img_path = split_dir / f"{frame_id}.jpg"
        if not img_path.is_file():
          for suffix in IMAGE_SUFFIXES:
            candidate = split_dir / f"{frame_id}{suffix}"
            if candidate.is_file():
              img_path = candidate
              break

      if raw_lbl:
        lbl_path = Path(str(raw_lbl))
      elif proc_lbl:
        lbl_path = data_root / "labels" / row_split / str(proc_lbl)
      else:
        lbl_path = data_root / "labels" / row_split / f"{img_path.stem}.txt"

      records.append(
        {
          "frame_id": frame_id or img_path.stem,
          "group_id": group_id or img_path.stem,
          "image_path": img_path,
          "label_path": lbl_path,
        }
      )

  return records, compute_sha256(manifest_path)


def _latency_summary(latencies_ms: Sequence[float]) -> dict[str, float]:
  if not latencies_ms:
    return {"mean": 0.0, "median": 0.0, "p90": 0.0, "min": 0.0, "max": 0.0}
  ordered = sorted(float(x) for x in latencies_ms)
  n = len(ordered)

  def _pct(q: float) -> float:
    if n == 1:
      return ordered[0]
    pos = (q / 100.0) * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    w = pos - lo
    return ordered[lo] * (1.0 - w) + ordered[hi] * w

  return {
    "mean": sum(ordered) / float(n),
    "median": _pct(50.0),
    "p90": _pct(90.0),
    "min": ordered[0],
    "max": ordered[-1],
  }


def _resolve_arm_profile(
  arm: str,
  weights_override: str | None,
  expected_sha256: str | None,
  is_broadcast: bool,
  allow_broadcast_override: bool,
) -> tuple[Any, str]:
  if arm == "helmet_setb":
    weights_path = weights_override
    if not weights_path:
      candidates = sorted(Path("artifacts/kaggle_set_b/weights_local_only").glob("**/best.pt"))
      if not candidates:
        raise FileNotFoundError(
          "No weights supplied for arm 'helmet_setb' (pass --weights <path>)."
        )
      weights_path = str(candidates[0])
    actual_sha = (
      verify_weights_sha256(weights_path, expected_sha256)
      if expected_sha256
      else compute_sha256(weights_path)
    )
    cfg = {
      "checkpointId": "helmet_setb",
      "weightsPath": weights_path,
      "sha256": actual_sha,
      "runtime": "ultralytics",
      "imgsz": 1280,
      "conf": 0.25,
      "nmsIou": 0.55,
      "tileMode": "off",
      "classes": {0: "helmet"},
      "allowBroadcast": True,
    }
    profile = load_detector_profile(cfg, is_broadcast=is_broadcast, verify_weights=True)
    return profile, actual_sha

  base_cfg = dict(BUILTIN_DETECTOR_PROFILES[arm])
  if weights_override:
    base_cfg["weightsPath"] = weights_override
  if expected_sha256:
    base_cfg["sha256"] = expected_sha256
  if allow_broadcast_override:
    base_cfg["allowBroadcast"] = True

  profile = load_detector_profile(base_cfg, is_broadcast=is_broadcast, verify_weights=True)
  return profile, profile.weights_sha256


def _run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
  split_norm = args.split.strip().lower()
  is_locked = split_norm in LOCKED_SPLITS
  if is_locked and not args.locked_test_acknowledged:
    raise SystemExit(
      f"Refusing to run on locked split '{args.split}' without --locked-test-acknowledged."
    )

  if bool(args.dataset_yaml) == bool(args.split_manifest):
    raise SystemExit("Provide exactly one of --dataset-yaml or --split-manifest.")

  import cv2
  from ultralytics import YOLO

  if args.dataset_yaml:
    records, split_manifest_sha = _load_records_from_dataset_yaml(Path(args.dataset_yaml), split_norm)
    split_manifest_path = str(args.dataset_yaml)
  else:
    manifest_p = Path(args.split_manifest)
    data_root = Path(args.data_root) if args.data_root else DEFAULT_SET_B_HELMET_ROOT
    records, split_manifest_sha = _load_records_from_split_manifest(
      manifest_p, split_norm, data_root=data_root
    )
    split_manifest_path = str(manifest_p)

  if args.max_images is not None and args.max_images >= 0:
    records = records[: args.max_images]

  is_broadcast = not bool(args.non_broadcast)
  profile, checkpoint_sha = _resolve_arm_profile(
    arm=args.arm,
    weights_override=args.weights,
    expected_sha256=args.expected_sha256,
    is_broadcast=is_broadcast,
    allow_broadcast_override=bool(args.override_broadcast_guard),
  )

  operator = args.operator or os.environ.get("USERNAME") or os.environ.get("USER") or "unknown"
  if is_locked:
    _append_locked_test_touch(
      split=split_norm,
      arm=args.arm,
      checkpoint_sha256=checkpoint_sha,
      operator=operator,
    )

  imgsz = int(args.imgsz) if args.imgsz is not None else profile.imgsz
  conf = float(args.conf) if args.conf is not None else profile.conf
  nms_iou = float(args.iou) if args.iou is not None else profile.nms_iou

  model = YOLO(profile.weights_path)
  raw_names = getattr(model, "names", None) or profile.classes
  class_names = {str(k): str(v) for k, v in raw_names.items()}

  frames: list[dict[str, Any]] = []
  latencies_ms: list[float] = []
  total_official_detections = 0

  for rec in records:
    img_path: Path = rec["image_path"]
    if not img_path.is_file():
      raise FileNotFoundError(f"Benchmark image not found: {img_path}")
    img = cv2.imread(str(img_path))
    if img is None:
      raise RuntimeError(f"Failed to read image: {img_path}")
    img_h, img_w = img.shape[:2]
    gts = _yolo_label_to_xyxy(rec["label_path"], img_w, img_h)

    t0 = time.perf_counter()
    pred_out = model.predict(
      img,
      conf=conf,
      imgsz=imgsz,
      iou=nms_iou,
      device=args.device,
      verbose=False,
    )[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    latencies_ms.append(elapsed_ms)

    preds: list[dict[str, Any]] = []
    official_count = 0
    if pred_out.boxes is not None and len(pred_out.boxes) > 0:
      xyxy = pred_out.boxes.xyxy.cpu().numpy()
      scores = pred_out.boxes.conf.cpu().numpy()
      cls_ids = pred_out.boxes.cls.cpu().numpy()
      names = pred_out.names or raw_names
      for box, score, cid_raw in zip(xyxy, scores, cls_ids):
        cid = int(cid_raw)
        cname = str(names[cid]).strip().lower() if cid in names else str(cid)
        if args.arm == "gridiron_b0" and cname == "ref":
          official_count += 1
          continue
        if args.arm == "coco_b4" and cid != 0:
          continue
        if args.arm == "helmet_setb" and cid != 0:
          continue
        preds.append(
          {
            "box": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
            "confidence": float(score),
            "class_id": cid,
            "class_name": cname,
          }
        )

    total_official_detections += official_count
    frames.append(
      {
        "frame_id": rec["frame_id"],
        "group_id": rec["group_id"],
        "width": img_w,
        "height": img_h,
        "predictions": preds,
        "ground_truth": gts,
        "official_detections": official_count,
        "latency_ms": elapsed_ms,
      }
    )

  run_cfg = {
    "arm": args.arm,
    "split": split_norm,
    "checkpointId": profile.checkpoint_id,
    "checkpointSha256": checkpoint_sha,
    "imgsz": imgsz,
    "conf": conf,
    "iou": nms_iou,
    "device": args.device,
    "maxImages": args.max_images,
    "splitManifestSha256": split_manifest_sha,
  }
  config_hash = _sha256_bytes(json.dumps(run_cfg, sort_keys=True).encode("utf-8"))

  is_track_h = args.arm in ("gridiron_b0", "setA_b3", "coco_b4")
  if is_track_h:
    det_metrics = compute_detection_metrics(frames, iou_thresholds=(0.10, 0.25, 0.50))
    count_metrics = compute_count_metrics(frames, geometry_label="helmet")
    ci_inside = sum(
      compute_center_inside_rate(f["predictions"], f["ground_truth"])["inside_count"]
      for f in frames
    )
    ci_o2o = sum(
      compute_center_inside_rate(f["predictions"], f["ground_truth"])["one_to_one_count"]
      for f in frames
    )
    ci_total_gt = sum(len(f["ground_truth"]) for f in frames)
    track_label = "H_geometry_mismatched_diagnostic"
    small_box = compute_small_box_metrics(frames, height_cuts=(64, 96))
    summary: dict[str, Any] = {
      "center_inside_body_box_rate": (ci_inside / float(ci_total_gt)) if ci_total_gt > 0 else 0.0,
      "center_inside_one_to_one_rate": (ci_o2o / float(ci_total_gt)) if ci_total_gt > 0 else 0.0,
      "recall_at_iou": det_metrics["recall_by_threshold"],
      "exact22_helmets_rate": count_metrics["exact22_helmets_rate"],
      "exact22_helmets_matched_rate": count_metrics["exact22_helmets_matched_rate"],
      "count_mae": count_metrics["count_mae"],
      "count_bias": count_metrics["count_bias"],
      "official_detections": total_official_detections,
    }
  else:
    iou_range = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
    det_metrics = compute_detection_metrics(frames, iou_thresholds=iou_range)
    count_metrics = compute_count_metrics(frames, geometry_label="helmet")
    small_box = compute_small_box_metrics(frames, height_cuts=(64, 96))
    track_label = "helmet_detection"
    summary = {
      "precision": det_metrics["precision"],
      "recall": det_metrics["recall"],
      "f1": det_metrics["f1"],
      "map_50": det_metrics["map_50"],
      "map_50_95": det_metrics["map_50_95"],
      "fp_per_frame": det_metrics["fp_per_frame"],
      "exact22_helmets_rate": count_metrics["exact22_helmets_rate"],
      "exact22_helmets_matched_rate": count_metrics["exact22_helmets_matched_rate"],
      "small_box_recall": small_box["by_height"].get("lt_64", {}).get("recall"),
      "vertical_thirds": small_box["vertical_thirds"],
      "official_detections": total_official_detections,
    }

  report: dict[str, Any] = {
    "schemaVersion": 1,
    "generatedAtUtc": _utc_now_iso(),
    "track": track_label,
    "geometryMismatch": is_track_h,
    "geometryLabel": "helmet",
    "arm": args.arm,
    "split": split_norm,
    "nFrames": len(frames),
    "checkpointId": profile.checkpoint_id,
    "weightsPath": profile.weights_path,
    "checkpointSha256": checkpoint_sha,
    "classNames": class_names,
    "splitManifestPath": split_manifest_path,
    "splitManifestSha256": split_manifest_sha,
    "configHash": config_hash,
    "runConfig": run_cfg,
    "git": _git_info(),
    "packageVersions": _package_versions(),
    "official_detections": total_official_detections,
    "latency_ms": _latency_summary(latencies_ms),
    "summary": summary,
    "detection_metrics": det_metrics,
    "count_metrics": count_metrics,
    "small_box_metrics": small_box,
    "team_metrics": compute_team_metrics(frames),
    "notes": ["No em dashes used."],
  }
  return report


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Run reproducible detector benchmark evaluation.")
  parser.add_argument("--split", required=True, choices=("val", "test", "test_gold"))
  parser.add_argument("--arm", required=True, choices=SUPPORTED_ARMS)
  parser.add_argument("--dataset-yaml", default=None, help="Path to YOLO dataset.yaml.")
  parser.add_argument(
    "--split-manifest",
    default=None,
    help="Path to JSONL split manifest (e.g. data/manifests/kaggle_set_b/split_manifest.local.jsonl).",
  )
  parser.add_argument(
    "--data-root",
    default=None,
    help="Override YOLO root for --split-manifest (default: data/processed/kaggle_set_b/helmet_stills_yolo).",
  )
  parser.add_argument("--weights", default=None, help="Optional weights path override.")
  parser.add_argument("--expected-sha256", default=None, help="Optional expected checkpoint SHA-256.")
  parser.add_argument("--out", required=True, help="Output JSON report path.")
  parser.add_argument(
    "--locked-test-acknowledged",
    action="store_true",
    help="Required to evaluate on split 'test' or 'test_gold'.",
  )
  parser.add_argument("--operator", default=None, help="Operator name for locked test audit log.")
  parser.add_argument("--conf", type=float, default=None, help="Confidence threshold override.")
  parser.add_argument("--imgsz", type=int, default=None, help="Inference image size override.")
  parser.add_argument("--iou", type=float, default=None, help="NMS IoU threshold override.")
  parser.add_argument("--max-images", type=int, default=None, help="Optional image cap for smoke runs.")
  parser.add_argument("--device", default="cpu", help="Inference device (default: cpu).")
  parser.add_argument(
    "--non-broadcast",
    action="store_true",
    help="Mark evaluation input as non-broadcast (e.g. synthetic Set A).",
  )
  parser.add_argument(
    "--override-broadcast-guard",
    action="store_true",
    help="Explicitly allow non-broadcast checkpoint (e.g. setA_b3) as diagnostic on broadcast frames.",
  )
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  parser = build_parser()
  args = parser.parse_args(argv)
  report = _run_benchmark(args)
  out_path = Path(args.out)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  with out_path.open("w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2)
    handle.write("\n")
  print(f"Wrote benchmark report to {out_path} (nFrames={report['nFrames']}, arm={report['arm']}).")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
