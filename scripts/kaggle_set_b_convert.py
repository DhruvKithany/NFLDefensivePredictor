#!/usr/bin/env python3
"""Convert Kaggle Set B helmet labels into deterministic YOLO splits.

Supported lanes:
- helmet_stills (Lane A): image_labels.csv + images/ -> YOLO 1-class ('helmet').
- helmet_video_frames (Lane B): refused until video frame indexing convention is
  verified against rendered overlays.

Safety guarantees:
- Checks git check-ignore on processed and manifest roots unless --allow-tmp-output.
- Fails closed on unknown labels, annotation conflicts across duplicate images,
  and cross-split leakage (group key, SHA-256, or original filename).
- No silent bounding-box clipping.
- Deterministic SHA-256 group hashing (group_hash_sha256_v1) and sorted LF outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from PIL import Image

STILL_FILENAME_RE = re.compile(
    r"^(?P<game_key>\d+)_(?P<play_id>\d+)_(?P<view>[A-Za-z0-9]+)_frame(?P<frame>\d+)\.(?:jpg|jpeg|png)$",
    re.IGNORECASE,
)

CHUNK_SIZE = 65536
SPLITS = ("train", "val", "test_gold")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def ensure_gitignored(paths: list[Path]) -> None:
    """Verify every target output directory is ignored by git."""
    for path in paths:
        probe = path / ".gitignore_probe"
        result = subprocess.run(
            ["git", "check-ignore", "-q", str(probe)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Refusing to write to non-gitignored path: {path}. "
                "Ensure .gitignore covers this root (or pass --allow-tmp-output in unit tests)."
            )


def parse_still_filename(filename: str, canonical_family: str) -> dict[str, str]:
    match = STILL_FILENAME_RE.match(filename)
    if not match:
        raise ValueError(f"Cannot parse gameKey/playID from still filename: {filename!r}")
    game_key = match.group("game_key")
    play_id = match.group("play_id")
    view = match.group("view")
    frame = match.group("frame")
    group_key = f"{canonical_family}|{game_key}|{play_id}"
    return {
        "canonical_family": canonical_family,
        "game_key": game_key,
        "play_id": play_id,
        "view": view,
        "frame": frame,
        "group_key": group_key,
    }


def assign_split(
    group_key: str,
    seed: int,
    algorithm_version: str = "group_hash_sha256_v1",
    bucket_modulus: int = 10000,
    train_max_bucket: int = 7000,
    val_max_bucket: int = 8500,
) -> tuple[str, int]:
    """Deterministically map a group key to train / val / test_gold."""
    payload = f"{algorithm_version}|{seed}|{group_key}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    bucket = int.from_bytes(digest[:8], "big") % bucket_modulus
    if bucket < train_max_bucket:
        return "train", bucket
    if bucket < val_max_bucket:
        return "val", bucket
    return "test_gold", bucket


def apply_still_label_policy(label: Any, policy_map: dict[str, str]) -> str:
    """Apply still_label_actions policy; fail closed on missing or unknown labels."""
    if label is None or (isinstance(label, float) and math.isnan(label)):
        raise ValueError("Missing/NaN label encountered in image_labels.csv")
    label_str = str(label)
    if label_str not in policy_map:
        raise ValueError(
            f"Unknown label {label_str!r} under still_label_actions policy; failing closed."
        )
    action = policy_map[label_str]
    if action not in ("keep", "drop"):
        raise ValueError(f"Invalid policy action {action!r} for label {label_str!r}")
    return action


def filter_video_box(
    row: dict[str, Any],
    drop_identities: set[str],
    visibility_policy: dict[str, Any],
) -> tuple[bool, str]:
    """Apply video identity and visibility filtering rules (Lane B helper)."""
    label = row.get("label")
    if label is None or (isinstance(label, float) and math.isnan(label)) or str(label) == "":
        return False, "missing_identity"
    label_str = str(label)
    if label_str in drop_identities:
        return False, "dropped_identity"

    if "isSidelinePlayer" in row and visibility_policy.get("ha_drop_sideline_player", True):
        sideline = row["isSidelinePlayer"]
        if sideline is True or str(sideline).strip().lower() in ("true", "1"):
            return False, "sideline_player"

    if "visibility" in row:
        vis = row["visibility"]
        if vis is None or (isinstance(vis, float) and math.isnan(vis)) or str(vis).strip() == "":
            if not visibility_policy.get("id_allow_missing_visibility", True):
                return False, "missing_visibility"
        else:
            try:
                vis_num = float(vis)
            except (TypeError, ValueError):
                return False, "invalid_visibility"
            min_vis = float(visibility_policy.get("id_min_visibility", 1))
            if not math.isfinite(vis_num) or vis_num < min_vis:
                return False, "low_visibility"

    return True, "keep"


def convert_box_to_yolo(
    left: float,
    top: float,
    width: float,
    height: float,
    img_w: int,
    img_h: int,
    min_box_width_px: float = 4.0,
    min_box_height_px: float = 4.0,
    coordinate_tolerance_px: float = 1.0,
) -> tuple[tuple[float, float, float, float] | None, str | None]:
    """Validate pixel box and convert to normalized YOLO (xc, yc, w, h) without clipping."""
    try:
        lf = float(left)
        tp = float(top)
        wd = float(width)
        ht = float(height)
    except (TypeError, ValueError):
        return None, "non_numeric_coord"

    if not all(math.isfinite(v) for v in (lf, tp, wd, ht)):
        return None, "non_finite_coord"
    if img_w <= 0 or img_h <= 0:
        return None, "invalid_image_size"
    if wd < min_box_width_px:
        return None, "width_below_min"
    if ht < min_box_height_px:
        return None, "height_below_min"

    tol = float(coordinate_tolerance_px)
    if lf < -tol or tp < -tol or (lf + wd) > (img_w + tol) or (tp + ht) > (img_h + tol):
        return None, "out_of_bounds"

    xc = (lf + wd / 2.0) / float(img_w)
    yc = (tp + ht / 2.0) / float(img_h)
    wn = wd / float(img_w)
    hn = ht / float(img_h)

    if not (0.0 < xc < 1.0 and 0.0 < yc < 1.0 and 0.0 < wn <= 1.0 and 0.0 < hn <= 1.0):
        return None, "normalized_out_of_range"

    return (xc, yc, wn, hn), None


def format_yolo_rows(rows: list[dict[str, Any]], class_id: int = 0) -> list[str]:
    """Deterministically sort boxes by (top, left, height, width, label) and format 6-dec YOLO."""
    ordered = sorted(
        rows,
        key=lambda r: (float(r["top"]), float(r["left"]), float(r["height"]), float(r["width"]), str(r["label"])),
    )
    return [
        f"{class_id} {r['xc']:.6f} {r['yc']:.6f} {r['wn']:.6f} {r['hn']:.6f}"
        for r in ordered
    ]


def check_leakage(records: list[dict[str, Any]]) -> None:
    """Fail closed if any group_key, sha256, original_filename, or duplicate_cluster_id crosses splits."""
    key_fields = ("group_key", "sha256", "original_filename", "duplicate_cluster_id")
    for field in key_fields:
        seen: dict[str, set[str]] = {}
        for rec in records:
            value = rec.get(field)
            if value is None or value == "":
                continue
            seen.setdefault(str(value), set()).add(str(rec["split"]))
        overlaps = {val: sorted(sp) for val, sp in seen.items() if len(sp) > 1}
        if overlaps:
            sample = dict(sorted(overlaps.items())[:5])
            raise ValueError(f"Split leakage detected on {field!r}: {sample}")


def compute_gold_manifest_hash(entries: list[dict[str, Any]]) -> str:
    """Compute canonical SHA-256 digest of gold_manifest.local.jsonl content."""
    ordered = sorted(entries, key=lambda e: (e["processed_filename"], e["sha256"]))
    canonical = "".join(json.dumps(e, sort_keys=True) + "\n" for e in ordered)
    return sha256_bytes(canonical.encode("utf-8"))


def _canonical_annotation_signature(df_slice: pd.DataFrame) -> str:
    tuples = sorted(
        (
            str(row.label),
            float(row.left),
            float(row.width),
            float(row.top),
            float(row.height),
        )
        for row in df_slice.itertuples(index=False)
    )
    return sha256_bytes(json.dumps(tuples).encode("utf-8"))


def _write_json_lf(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _write_jsonl_lf(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")


def _write_yaml_lf(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(payload, sort_keys=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def convert_helmet_stills(
    config: dict[str, Any],
    raw_root: Path,
    processed_root: Path,
    manifest_root: Path,
    label_policy_version: str,
    split_seed: int,
    overwrite: bool,
) -> dict[str, Any]:
    expected_policy = str(config["label_policy_version"])
    if label_policy_version != expected_policy:
        raise ValueError(
            f"Requested label_policy_version {label_policy_version!r} does not match "
            f"config label_policy_version {expected_policy!r}"
        )

    algorithm_version = str(config["split_algorithm_version"])
    canonical_family = str(config["canonical_family"])
    still_policy: dict[str, str] = {str(k): str(v) for k, v in config["still_label_actions"].items()}
    min_w = float(config["min_box_width_px"])
    min_h = float(config["min_box_height_px"])
    tol = float(config["coordinate_tolerance_px"])
    include_empty = bool(config.get("include_empty_images", False))
    thresholds = config["split_thresholds"]
    bucket_mod = int(thresholds["bucket_modulus"])
    train_max = int(thresholds["train_max_bucket"])
    val_max = int(thresholds["val_max_bucket"])

    out_dir = processed_root / "helmet_stills_yolo"
    if out_dir.exists() and any(out_dir.rglob("*")):
        if not overwrite:
            raise RuntimeError(
                f"Output directory {out_dir} is not empty. Re-run with --overwrite to replace."
            )
        shutil.rmtree(out_dir)

    for split in SPLITS:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Load per-competition image_labels.csv and index images present on disk.
    competitions = sorted(config["competitions"], key=lambda c: c["source_code"])
    source_csv_rows: dict[str, pd.DataFrame] = {}
    csv_hashes: dict[str, str] = {}
    seen_csv_hashes: set[str] = set()

    input_csv_rows_raw = 0
    deduped_csv_file_rows = 0
    rows_for_present_images = 0
    rows_for_missing_images = 0
    rows_for_duplicate_images = 0
    kept_boxes_total = 0
    dropped_policy_boxes = 0
    dropped_invalid_boxes = 0
    invalid_reason_counts: dict[str, int] = {}
    label_action_counts: dict[str, int] = {}

    candidate_images: list[dict[str, Any]] = []
    for comp in competitions:
        slug = comp["slug"]
        src_code = comp["source_code"]
        comp_dir = raw_root / slug
        csv_path = comp_dir / comp["image_labels_csv"]
        images_dir = comp_dir / comp["images_dir"]
        if not csv_path.exists():
            continue

        c_hash = sha256_file(csv_path)
        csv_hashes[src_code] = c_hash
        df = pd.read_csv(csv_path)
        required_cols = {"image", "label", "left", "width", "top", "height"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(f"{csv_path} missing required columns: {sorted(missing_cols)}")

        input_csv_rows_raw += int(len(df))
        if c_hash in seen_csv_hashes:
            deduped_csv_file_rows += int(len(df))
        else:
            seen_csv_hashes.add(c_hash)
            source_csv_rows[src_code] = df

        # Validate every label value across the CSV immediately (fail closed)
        for lbl in df["label"].tolist():
            apply_still_label_policy(lbl, still_policy)

        if not images_dir.exists():
            continue

        grouped = {name: grp for name, grp in df.groupby("image", sort=True)}
        present_files = sorted(
            (p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")),
            key=lambda p: p.name,
        )
        present_names = {p.name for p in present_files}

        # Only count missing/present against unique CSV sources (if CSV was byte-identical across comps,
        # avoid double-counting its rows; images on disk are still scanned for SHA dedupe).
        is_primary_csv = source_csv_rows.get(src_code) is df
        if is_primary_csv:
            for img_name, grp in grouped.items():
                if img_name not in present_names:
                    rows_for_missing_images += int(len(grp))

        for img_path in present_files:
            if img_path.name not in grouped:
                continue
            grp = grouped[img_path.name]
            candidate_images.append(
                {
                    "source_code": src_code,
                    "competition": slug,
                    "path": img_path,
                    "original_filename": img_path.name,
                    "sha256": sha256_file(img_path),
                    "df": grp,
                    "is_primary_csv": is_primary_csv,
                }
            )

    if not source_csv_rows:
        raise FileNotFoundError(f"No image_labels.csv found under {raw_root}")

    # Track unique images present on disk that match CSV rows.
    candidate_images.sort(key=lambda c: (c["source_code"], c["original_filename"]))
    by_sha: dict[str, dict[str, Any]] = {}
    unique_images_discovered = len(candidate_images)
    images_skipped_duplicate = 0
    images_skipped_no_kept_boxes = 0
    images_written = 0

    split_records: list[dict[str, Any]] = []
    gold_records: list[dict[str, Any]] = []
    split_counts: dict[str, int] = {s: 0 for s in SPLITS}
    split_box_counts: dict[str, int] = {s: 0 for s in SPLITS}
    split_group_sets: dict[str, set[str]] = {s: set() for s in SPLITS}

    for item in candidate_images:
        sha = item["sha256"]
        sig = _canonical_annotation_signature(item["df"])

        if sha in by_sha:
            existing = by_sha[sha]
            if existing["ann_sig"] != sig:
                raise ValueError(
                    f"Conflicting annotations for duplicate image SHA-256 {sha}: "
                    f"{existing['source_code']}/{existing['original_filename']} vs "
                    f"{item['source_code']}/{item['original_filename']}"
                )
            existing["duplicate_sources"].append(f"{item['source_code']}:{item['original_filename']}")
            images_skipped_duplicate += 1
            if item["is_primary_csv"]:
                rows_for_present_images += int(len(item["df"]))
                rows_for_duplicate_images += int(len(item["df"]))
            continue

        by_sha[sha] = {
            **item,
            "ann_sig": sig,
            "duplicate_sources": [],
        }

    # Check if any primary-CSV image was only present in a secondary competition (for reconciliation)
    primary_present_names = {
        rec["original_filename"] for rec in by_sha.values() if rec["is_primary_csv"]
    }
    # Recompute exact reconciliation across primary unique CSVs cleanly
    unique_csv_rows = sum(int(len(df)) for df in source_csv_rows.values())
    present_unique_csv_rows = 0
    missing_unique_csv_rows = 0
    for src_code, df in source_csv_rows.items():
        present_for_src = {c["original_filename"] for c in candidate_images if c["source_code"] == src_code}
        mask = df["image"].isin(present_for_src)
        present_unique_csv_rows += int(mask.sum())
        missing_unique_csv_rows += int((~mask).sum())
    rows_for_present_images = present_unique_csv_rows
    rows_for_missing_images = missing_unique_csv_rows

    # Count rows belonging to non-primary duplicate SHA images that lived in a primary CSV
    rows_for_duplicate_images = 0
    kept_image_shas = set()
    for sha in sorted(by_sha.keys()):
        entry = by_sha[sha]
        img_path: Path = entry["path"]
        orig_name: str = entry["original_filename"]
        meta = parse_still_filename(orig_name, canonical_family)
        split, bucket = assign_split(
            group_key=meta["group_key"],
            seed=split_seed,
            algorithm_version=algorithm_version,
            bucket_modulus=bucket_mod,
            train_max_bucket=train_max,
            val_max_bucket=val_max,
        )

        with Image.open(img_path) as im:
            img_w, img_h = im.size

        kept_rows: list[dict[str, Any]] = []
        img_dropped_policy = 0
        img_dropped_invalid = 0
        for row in entry["df"].itertuples(index=False):
            action = apply_still_label_policy(row.label, still_policy)
            lbl_key = f"{row.label}:{action}"
            label_action_counts[lbl_key] = label_action_counts.get(lbl_key, 0) + 1
            if action == "drop":
                img_dropped_policy += 1
                dropped_policy_boxes += 1
                continue
            yolo_box, reason = convert_box_to_yolo(
                left=row.left,
                top=row.top,
                width=row.width,
                height=row.height,
                img_w=img_w,
                img_h=img_h,
                min_box_width_px=min_w,
                min_box_height_px=min_h,
                coordinate_tolerance_px=tol,
            )
            if yolo_box is None:
                img_dropped_invalid += 1
                dropped_invalid_boxes += 1
                reason_key = reason or "invalid"
                invalid_reason_counts[reason_key] = invalid_reason_counts.get(reason_key, 0) + 1
                continue
            xc, yc, wn, hn = yolo_box
            kept_rows.append(
                {
                    "label": str(row.label),
                    "left": float(row.left),
                    "top": float(row.top),
                    "width": float(row.width),
                    "height": float(row.height),
                    "xc": xc,
                    "yc": yc,
                    "wn": wn,
                    "hn": hn,
                }
            )
            kept_boxes_total += 1

        if not kept_rows and not include_empty:
            images_skipped_no_kept_boxes += 1
            continue

        # If this primary-CSV image was deduplicated earlier, rows_for_duplicate_images handles it
        kept_image_shas.add(sha)

        stem = f"{entry['source_code']}_{sha[:16]}"
        processed_img_name = f"{stem}.jpg"
        processed_lbl_name = f"{stem}.txt"

        dst_img = out_dir / "images" / split / processed_img_name
        dst_lbl = out_dir / "labels" / split / processed_lbl_name
        shutil.copy2(img_path, dst_img)

        yolo_lines = format_yolo_rows(kept_rows, class_id=0)
        label_bytes = ("\n".join(yolo_lines) + ("\n" if yolo_lines else "")).encode("utf-8")
        with dst_lbl.open("wb") as fh:
            fh.write(label_bytes)

        images_written += 1
        split_counts[split] += 1
        split_box_counts[split] += len(kept_rows)
        split_group_sets[split].add(meta["group_key"])

        label_sha = sha256_bytes(label_bytes)
        record = {
            "image_id": stem,
            "source_code": entry["source_code"],
            "competition": entry["competition"],
            "original_filename": orig_name,
            "processed_filename": processed_img_name,
            "label_filename": processed_lbl_name,
            "sha256": sha,
            "label_sha256": label_sha,
            "duplicate_cluster_id": sha,
            "duplicate_sources": sorted(entry["duplicate_sources"]),
            "canonical_family": meta["canonical_family"],
            "game_key": meta["game_key"],
            "play_id": meta["play_id"],
            "view": meta["view"],
            "frame": meta["frame"],
            "group_key": meta["group_key"],
            "split": split,
            "hash_bucket": bucket,
            "width": int(img_w),
            "height": int(img_h),
            "kept_boxes": len(kept_rows),
            "dropped_policy_boxes": img_dropped_policy,
            "dropped_invalid_boxes": img_dropped_invalid,
        }
        split_records.append(record)
        if split == "test_gold":
            gold_records.append(
                {
                    "image_id": stem,
                    "processed_filename": processed_img_name,
                    "label_filename": processed_lbl_name,
                    "sha256": sha,
                    "label_sha256": label_sha,
                    "group_key": meta["group_key"],
                    "source_code": entry["source_code"],
                    "kept_boxes": len(kept_rows),
                }
            )

    # Compute exact row reconciliation for duplicate primary-CSV images
    for item in candidate_images:
        if item["is_primary_csv"] and item["sha256"] in by_sha:
            canon = by_sha[item["sha256"]]
            if not (
                canon["source_code"] == item["source_code"]
                and canon["original_filename"] == item["original_filename"]
            ):
                rows_for_duplicate_images += int(len(item["df"]))

    # Fail-closed leakage verification
    check_leakage(split_records)

    # Arithmetic reconciliation
    reconciled_csv_raw = unique_csv_rows + deduped_csv_file_rows
    reconciled_unique_csv = rows_for_present_images + rows_for_missing_images
    reconciled_present_rows = (
        kept_boxes_total + dropped_policy_boxes + dropped_invalid_boxes + rows_for_duplicate_images
    )
    reconciled_images = images_written + images_skipped_duplicate + images_skipped_no_kept_boxes

    # Account for edge case where secondary-only image (non-primary CSV) was kept uniquely
    secondary_only_rows = sum(
        int(len(entry["df"])) for entry in by_sha.values() if not entry["is_primary_csv"]
    )
    reconciled_present_plus_secondary = rows_for_present_images + secondary_only_rows

    if reconciled_csv_raw != input_csv_rows_raw:
        raise AssertionError(
            f"CSV raw row reconciliation mismatch: {reconciled_csv_raw} != {input_csv_rows_raw}"
        )
    if reconciled_unique_csv != unique_csv_rows:
        raise AssertionError(
            f"Unique CSV row reconciliation mismatch: {reconciled_unique_csv} != {unique_csv_rows}"
        )
    if reconciled_present_rows != reconciled_present_plus_secondary:
        raise AssertionError(
            f"Box row reconciliation mismatch: {reconciled_present_rows} != {reconciled_present_plus_secondary}"
        )
    if reconciled_images != unique_images_discovered:
        raise AssertionError(
            f"Image reconciliation mismatch: {reconciled_images} != {unique_images_discovered}"
        )

    split_records.sort(key=lambda r: (r["split"], r["processed_filename"]))
    gold_records.sort(key=lambda r: (r["processed_filename"], r["sha256"]))
    gold_manifest_sha256 = compute_gold_manifest_hash(gold_records)

    dataset_yaml = {
        "path": str(out_dir.as_posix()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test_gold",
        "nc": 1,
        "names": {0: "helmet"},
    }
    _write_yaml_lf(out_dir / "helmet_stills.yaml", dataset_yaml)

    manifest_root.mkdir(parents=True, exist_ok=True)
    _write_jsonl_lf(manifest_root / "split_manifest.local.jsonl", split_records)
    _write_jsonl_lf(manifest_root / "gold_manifest.local.jsonl", gold_records)

    report: dict[str, Any] = {
        "schema_version": int(config.get("schema_version", 1)),
        "lane": "helmet_stills",
        "label_policy_version": label_policy_version,
        "split_algorithm_version": algorithm_version,
        "split_seed": int(split_seed),
        "canonical_family": canonical_family,
        "csv_sha256": {k: csv_hashes[k] for k in sorted(csv_hashes)},
        "gold_manifest_sha256": gold_manifest_sha256,
        "reconciliation": {
            "input_csv_rows_raw": input_csv_rows_raw,
            "deduped_csv_file_rows": deduped_csv_file_rows,
            "unique_csv_rows": unique_csv_rows,
            "rows_for_present_images": rows_for_present_images,
            "rows_for_missing_images": rows_for_missing_images,
            "rows_for_secondary_only_images": secondary_only_rows,
            "rows_for_duplicate_images": rows_for_duplicate_images,
            "kept_boxes": kept_boxes_total,
            "dropped_policy_boxes": dropped_policy_boxes,
            "dropped_invalid_boxes": dropped_invalid_boxes,
            "unique_images_discovered": unique_images_discovered,
            "images_written": images_written,
            "images_skipped_duplicate": images_skipped_duplicate,
            "images_skipped_no_kept_boxes": images_skipped_no_kept_boxes,
            "invalid_box_reasons": {k: invalid_reason_counts[k] for k in sorted(invalid_reason_counts)},
            "label_action_counts": {k: label_action_counts[k] for k in sorted(label_action_counts)},
        },
        "splits": {
            s: {
                "images": split_counts[s],
                "boxes": split_box_counts[s],
                "groups": len(split_group_sets[s]),
            }
            for s in SPLITS
        },
        "leakage_checks": {
            "group_key_overlap": 0,
            "sha256_overlap": 0,
            "original_filename_overlap": 0,
            "duplicate_cluster_overlap": 0,
            "passed": True,
        },
    }
    _write_json_lf(manifest_root / "conversion_report.local.json", report)
    return report


def check_video_lane_ready(config: dict[str, Any]) -> tuple[bool, str]:
    base = config.get("video_frame_index_base")
    verified = bool(config.get("video_frame_index_verified", False))
    if base is None or not verified:
        return (
            False,
            "Refusing helmet_video_frames lane: video_frame_index_base is not set "
            "and video_frame_index_verified is false (pending overlay verification proof).",
        )
    return True, "ready"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Kaggle Set B annotations to YOLO format.")
    parser.add_argument(
        "--lane",
        choices=("helmet_stills", "helmet_video_frames", "all"),
        default="helmet_stills",
        help="Conversion lane to run.",
    )
    parser.add_argument(
        "--label-policy-version",
        default="set_b_helmet_v1",
        help="Label policy version identifier.",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=20270102,
        help="Deterministic split seed.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output directory contents.",
    )
    parser.add_argument(
        "--config",
        default="config/kaggle_set_b.yaml",
        help="Path to Set B YAML configuration.",
    )
    parser.add_argument("--raw-root", default=None, help="Override raw Kaggle root directory.")
    parser.add_argument("--processed-root", default=None, help="Override processed output root directory.")
    parser.add_argument("--manifest-root", default=None, help="Override manifest output root directory.")
    parser.add_argument(
        "--allow-tmp-output",
        action="store_true",
        help="Skip git check-ignore guard (intended strictly for isolated unit tests).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(Path(args.config))

    raw_root = Path(args.raw_root or config["paths"]["raw_root"])
    processed_root = Path(args.processed_root or config["paths"]["processed_root"])
    manifest_root = Path(args.manifest_root or config["paths"]["manifest_root"])

    if args.lane in ("helmet_video_frames", "all"):
        ready, msg = check_video_lane_ready(config)
        if not ready:
            print(f"ERROR: {msg}", file=sys.stderr)
            return 2

    if not args.allow_tmp_output:
        try:
            ensure_gitignored([processed_root, manifest_root])
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    if args.lane in ("helmet_stills", "all"):
        try:
            report = convert_helmet_stills(
                config=config,
                raw_root=raw_root,
                processed_root=processed_root,
                manifest_root=manifest_root,
                label_policy_version=args.label_policy_version,
                split_seed=args.split_seed,
                overwrite=args.overwrite,
            )
        except Exception as exc:
            print(f"ERROR: Conversion failed: {exc}", file=sys.stderr)
            return 1

        rec = report["reconciliation"]
        print(
            f"Converted helmet_stills: {rec['images_written']} images written, "
            f"{rec['kept_boxes']} boxes kept, "
            f"{rec['dropped_policy_boxes']} policy-dropped, "
            f"{rec['dropped_invalid_boxes']} invalid-dropped."
        )
        print(
            "Splits: "
            + ", ".join(
                f"{s}={report['splits'][s]['images']} imgs/{report['splits'][s]['boxes']} boxes"
                for s in SPLITS
            )
        )
        print(f"Gold manifest SHA-256: {report['gold_manifest_sha256']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
