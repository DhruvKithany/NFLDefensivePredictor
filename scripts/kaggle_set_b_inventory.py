#!/usr/bin/env python3
"""Inventory, integrity-check, and optionally extract Kaggle Set B raw files.

Outputs idempotent, sorted-key, LF-delimited manifests under the manifest root:
- download_manifest.local.json
- file_manifest.local.jsonl

Safety guarantees:
- Rejects zip path traversal, absolute paths, drive letters, and symlinks.
- Runs zipfile.ZipFile.testzip() before extracting any member.
- Never prints credentials or skips outside --raw-root / --manifest-root.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import zipfile
from pathlib import Path, PureWindowsPath
from typing import Any

import pandas as pd
import yaml

CREDENTIAL_PATTERNS = (
    re.compile(r"(?i)^kaggle\.json$"),
    re.compile(r"(?i)^\.env(\..*)?$"),
    re.compile(r"(?i).*token.*"),
    re.compile(r"(?i)\.(key|pem)$"),
)

DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
CHUNK_SIZE = 65536
CSV_CHUNK_ROWS = 50000


def is_credential_filename(name: str) -> bool:
    return any(pattern.search(name) for pattern in CREDENTIAL_PATTERNS)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def ensure_within_root(path: Path, root: Path, label: str) -> Path:
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    if not (resolved_path == resolved_root or resolved_path.is_relative_to(resolved_root)):
        raise ValueError(f"{label} escapes allowed root {resolved_root}: {resolved_path}")
    return resolved_path


def validate_zip_member(info: zipfile.ZipInfo, dest_dir: Path) -> Path | None:
    """Validate a zip archive member path and type.

    Returns the safe resolved destination path for files/directories,
    or raises ValueError if the member is unsafe (traversal, absolute path,
    Windows drive prefix, null byte, or symlink).
    """
    raw_name = info.filename
    if not raw_name or "\x00" in raw_name:
        raise ValueError(f"Unsafe empty or null-byte zip member: {raw_name!r}")

    unix_mode = (info.external_attr >> 16) & 0o170000
    if unix_mode == stat.S_IFLNK:
        raise ValueError(f"Refusing symlink zip member: {raw_name!r}")

    if raw_name.startswith(("/", "\\")):
        raise ValueError(f"Refusing absolute zip member: {raw_name!r}")

    win_path = PureWindowsPath(raw_name)
    if win_path.drive or DRIVE_PREFIX_RE.match(raw_name):
        raise ValueError(f"Refusing drive-prefixed zip member: {raw_name!r}")

    normalized = raw_name.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ValueError(f"Refusing path-traversal zip member: {raw_name!r}")

    if not parts:
        return None

    dest_root = dest_dir.resolve()
    target = (dest_root / Path(*parts)).resolve()
    if not target.is_relative_to(dest_root):
        raise ValueError(f"Zip member escapes extraction directory: {raw_name!r}")
    return target


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> dict[str, Any]:
    """Verify zip integrity and extract all members safely into dest_dir."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    extracted_files = 0
    skipped_dirs = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"Zip integrity check failed on {zip_path}: corrupt member {bad_member!r}")

        plan: list[tuple[zipfile.ZipInfo, Path]] = []
        for info in zf.infolist():
            target = validate_zip_member(info, dest_root)
            if target is None:
                continue
            if is_credential_filename(target.name):
                raise ValueError(f"Refusing credential-like zip member: {info.filename!r}")
            plan.append((info, target))

        for info, target in plan:
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                skipped_dirs += 1
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                while True:
                    chunk = src.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    dst.write(chunk)
            extracted_files += 1

    return {
        "zip_path": zip_path.name,
        "dest_dir": str(dest_dir.as_posix()),
        "extracted_files": extracted_files,
        "directories": skipped_dirs,
    }


def _merge_dtype(current: str | None, incoming: str) -> str:
    if current is None:
        return incoming
    if current == incoming:
        return current
    numeric_order = {"bool": 0, "int64": 1, "float64": 2}
    if current in numeric_order and incoming in numeric_order:
        return current if numeric_order[current] >= numeric_order[incoming] else incoming
    return "object"


def profile_csv(path: Path) -> dict[str, Any]:
    """Compute header, row count, null counts, and coarse dtypes via chunked read."""
    headers: list[str] = []
    row_count = 0
    null_counts: dict[str, int] = {}
    dtypes: dict[str, str | None] = {}

    reader = pd.read_csv(path, chunksize=CSV_CHUNK_ROWS, low_memory=False)
    for chunk in reader:
        if not headers:
            headers = [str(col) for col in chunk.columns]
            null_counts = {col: 0 for col in headers}
            dtypes = {col: None for col in headers}
        row_count += int(len(chunk))
        chunk_nulls = chunk.isna().sum()
        for col in headers:
            null_counts[col] += int(chunk_nulls[col])
            col_dtype = str(chunk[col].dtype)
            if col_dtype.startswith("int"):
                coarse = "int64"
            elif col_dtype.startswith("float"):
                coarse = "float64"
            elif col_dtype == "bool":
                coarse = "bool"
            else:
                coarse = "object"
            dtypes[col] = _merge_dtype(dtypes[col], coarse)

    if not headers:
        empty_df = pd.read_csv(path, nrows=0)
        headers = [str(col) for col in empty_df.columns]
        null_counts = {col: 0 for col in headers}
        dtypes = {col: "object" for col in headers}

    return {
        "headers": headers,
        "row_count": row_count,
        "null_counts": {k: null_counts[k] for k in sorted(null_counts)},
        "dtypes": {k: (dtypes[k] or "object") for k in sorted(dtypes)},
    }


def write_json_lf(path: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def write_jsonl_lf(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(record, sort_keys=True) + "\n")


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def inventory_competition(
    slug: str,
    comp_dir: Path,
    raw_root: Path,
    extract: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ensure_within_root(comp_dir, raw_root, f"competition dir {slug}")
    if not comp_dir.exists():
        return (
            {
                "slug": slug,
                "present": False,
                "file_count": 0,
                "total_bytes": 0,
                "zip_checks": [],
                "extractions": [],
                "csv_profiles": {},
            },
            [],
        )

    zip_checks: list[dict[str, Any]] = []
    extractions: list[dict[str, Any]] = []

    zip_files = sorted(
        p for p in comp_dir.rglob("*.zip") if p.is_file() and not is_credential_filename(p.name)
    )
    for zp in zip_files:
        ensure_within_root(zp, raw_root, f"zip file {zp.name}")
        with zipfile.ZipFile(zp, "r") as zf:
            bad = zf.testzip()
            member_count = len(zf.infolist())
            dest_preview = comp_dir / "extracted"
            for info in zf.infolist():
                validate_zip_member(info, dest_preview)
        zip_checks.append(
            {
                "relative_path": zp.relative_to(comp_dir).as_posix(),
                "integrity_ok": bad is None,
                "bad_member": bad,
                "member_count": member_count,
            }
        )
        if bad is not None:
            raise ValueError(f"Zip integrity check failed for {zp}: {bad}")
        if extract:
            extract_target = ensure_within_root(comp_dir / "extracted", raw_root, "extract target")
            extractions.append(safe_extract_zip(zp, extract_target))

    file_records: list[dict[str, Any]] = []
    csv_profiles: dict[str, Any] = {}
    total_bytes = 0

    all_files = sorted(
        (p for p in comp_dir.rglob("*") if p.is_file() and not is_credential_filename(p.name)),
        key=lambda item: item.relative_to(comp_dir).as_posix(),
    )
    for fp in all_files:
        rel_path = fp.relative_to(comp_dir).as_posix()
        size = int(fp.stat().st_size)
        sha = sha256_file(fp)
        total_bytes += size
        ext = fp.suffix.lower()
        record: dict[str, Any] = {
            "competition": slug,
            "relative_path": rel_path,
            "bytes": size,
            "sha256": sha,
            "extension": ext,
        }
        if ext == ".csv":
            profile = profile_csv(fp)
            csv_profiles[rel_path] = profile
            record["csv_row_count"] = profile["row_count"]
            record["csv_headers"] = profile["headers"]
        file_records.append(record)

    summary: dict[str, Any] = {
        "slug": slug,
        "present": True,
        "file_count": len(file_records),
        "total_bytes": total_bytes,
        "zip_checks": sorted(zip_checks, key=lambda x: x["relative_path"]),
        "extractions": sorted(extractions, key=lambda x: x["zip_path"]),
        "csv_profiles": {k: csv_profiles[k] for k in sorted(csv_profiles)},
    }
    return summary, file_records


def find_cross_competition_duplicates(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_hash: dict[str, list[dict[str, str]]] = {}
    for rec in records:
        by_hash.setdefault(rec["sha256"], []).append(
            {
                "competition": rec["competition"],
                "relative_path": rec["relative_path"],
            }
        )
    dups: list[dict[str, Any]] = []
    for sha, entries in sorted(by_hash.items()):
        comps = {entry["competition"] for entry in entries}
        if len(comps) > 1:
            dups.append(
                {
                    "sha256": sha,
                    "entries": sorted(entries, key=lambda e: (e["competition"], e["relative_path"])),
                }
            )
    return dups


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inventory Kaggle Set B raw archives and extracted files.")
    parser.add_argument(
        "--competition",
        default="all",
        help="Competition slug or 'all' (default: all).",
    )
    parser.add_argument(
        "--raw-root",
        default="data/raw/kaggle",
        help="Root directory holding raw Kaggle competition directories.",
    )
    parser.add_argument(
        "--manifest-root",
        default="data/manifests/kaggle_set_b",
        help="Root directory for generated local manifests.",
    )
    parser.add_argument(
        "--config",
        default="config/kaggle_set_b.yaml",
        help="Path to Set B YAML configuration.",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Safely extract verified zip archives into <competition>/extracted/.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(Path(args.config))
    configured_slugs = [entry["slug"] for entry in config["competitions"]]

    if args.competition == "all":
        slugs = configured_slugs
    else:
        if args.competition not in configured_slugs:
            print(
                f"ERROR: Unknown competition slug {args.competition!r}. "
                f"Expected one of {configured_slugs} or 'all'.",
                file=sys.stderr,
            )
            return 2
        slugs = [args.competition]

    raw_root = Path(args.raw_root)
    manifest_root = Path(args.manifest_root)

    # Guard against path traversal on CLI root arguments
    raw_root_resolved = raw_root.resolve()
    manifest_root_resolved = manifest_root.resolve()
    manifest_root_resolved.mkdir(parents=True, exist_ok=True)

    comp_summaries: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []

    try:
        for slug in sorted(slugs):
            comp_dir = raw_root_resolved / slug
            summary, records = inventory_competition(
                slug=slug,
                comp_dir=comp_dir,
                raw_root=raw_root_resolved,
                extract=args.extract,
            )
            comp_summaries[slug] = summary
            all_records.extend(records)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    all_records.sort(key=lambda r: (r["competition"], r["relative_path"]))
    cross_dups = find_cross_competition_duplicates(all_records)

    download_manifest: dict[str, Any] = {
        "schema_version": int(config.get("schema_version", 1)),
        "canonical_family": str(config["canonical_family"]),
        "competitions": comp_summaries,
        "total_files": len(all_records),
        "total_bytes": sum(r["bytes"] for r in all_records),
        "cross_competition_duplicate_hashes": len(cross_dups),
        "cross_competition_duplicates": cross_dups,
    }

    download_manifest_path = ensure_within_root(
        manifest_root_resolved / "download_manifest.local.json",
        manifest_root_resolved,
        "download manifest",
    )
    file_manifest_path = ensure_within_root(
        manifest_root_resolved / "file_manifest.local.jsonl",
        manifest_root_resolved,
        "file manifest",
    )

    write_json_lf(download_manifest_path, download_manifest)
    write_jsonl_lf(file_manifest_path, all_records)

    print(
        f"Inventory complete: {len(all_records)} files, "
        f"{len(cross_dups)} cross-competition duplicate hash(es)."
    )
    print(f"  Wrote {download_manifest_path.name}")
    print(f"  Wrote {file_manifest_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
