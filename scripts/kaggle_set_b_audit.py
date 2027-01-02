#!/usr/bin/env python3
"""CI-safe repository audit for Kaggle Set B data isolation and rights docs.

Safe to run without any Set B files present on disk. Exits nonzero on violations:
- Required Set B directories not covered by .gitignore.
- Forbidden path prefixes or extensions in git status, staged diff, or tracked index.
- Staged file SHA-256 matching any hash recorded in local Set B manifests (if present).
- Newly staged files exceeding max_tracked_file_bytes (default 5 MB).
- Missing or incomplete no-redistribution wording in DATASETS.md or docs/DATA_RIGHTS_SET_B.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

CHUNK_SIZE = 65536


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def normalize_repo_path(path_str: str) -> str:
    return path_str.replace("\\", "/").lstrip("./")


def find_forbidden_paths(
    paths: list[str],
    forbidden_prefixes: list[str],
    forbidden_extensions: list[str],
) -> list[dict[str, str]]:
    """Identify paths matching forbidden Set B prefixes or media/weight extensions."""
    norm_prefixes = [normalize_repo_path(p) for p in forbidden_prefixes]
    norm_exts = {ext.lower() for ext in forbidden_extensions}

    violations: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for raw_path in paths:
        norm = normalize_repo_path(raw_path)
        if not norm:
            continue
        for prefix in norm_prefixes:
            if norm.startswith(prefix) or norm == prefix.rstrip("/"):
                key = (norm, f"forbidden_prefix:{prefix}")
                if key not in seen:
                    seen.add(key)
                    violations.append({"path": norm, "reason": key[1]})
        ext = Path(norm).suffix.lower()
        if ext in norm_exts:
            key = (norm, f"forbidden_extension:{ext}")
            if key not in seen:
                seen.add(key)
                violations.append({"path": norm, "reason": key[1]})
    return violations


def check_gitignore_probes(probes: list[str]) -> list[str]:
    missing: list[str] = []
    for probe in probes:
        result = subprocess.run(
            ["git", "check-ignore", "-q", probe],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            missing.append(probe)
    return missing


def _git_lines(args: list[str]) -> list[str]:
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def parse_git_status_paths(status_lines: list[str]) -> list[str]:
    paths: list[str] = []
    for line in status_lines:
        if len(line) < 4:
            continue
        entry = line[3:].strip()
        if " -> " in entry:
            entry = entry.split(" -> ", 1)[1].strip()
        paths.append(entry.strip('"'))
    return paths


def load_local_manifest_hashes(manifest_root: Path) -> set[str]:
    """Load recorded SHA-256 hashes from local Set B manifests if they exist."""
    hashes: set[str] = set()
    if not manifest_root.exists():
        return hashes

    for jsonl_name in ("file_manifest.local.jsonl", "split_manifest.local.jsonl", "gold_manifest.local.jsonl"):
        p = manifest_root / jsonl_name
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for key in ("sha256", "label_sha256"):
                    val = rec.get(key)
                    if isinstance(val, str) and len(val) == 64:
                        hashes.add(val.lower())
    return hashes


def check_rights_docs(datasets_md: Path, rights_md: Path) -> list[str]:
    issues: list[str] = []

    if not datasets_md.exists():
        issues.append(f"Missing required doc: {datasets_md.as_posix()}")
    else:
        text = datasets_md.read_text(encoding="utf-8").lower()
        if "excluded from git" not in text and "no redistribution" not in text:
            issues.append(
                f"{datasets_md.as_posix()} must state excluded-from-git or no-redistribution policy."
            )
        if "redistribution" not in text:
            issues.append(f"{datasets_md.as_posix()} must mention redistribution restrictions.")

    if not rights_md.exists():
        issues.append(f"Missing required doc: {rights_md.as_posix()}")
    else:
        text = rights_md.read_text(encoding="utf-8").lower()
        if "zero redistribution" not in text and "no redistribution" not in text:
            issues.append(f"{rights_md.as_posix()} must contain explicit no/zero redistribution wording.")
        for slug in ("nfl-health-and-safety-helmet-assignment", "nfl-impact-detection"):
            if slug not in text:
                issues.append(f"{rights_md.as_posix()} missing competition entry: {slug}")

    return issues


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit repository for Kaggle Set B isolation.")
    parser.add_argument(
        "--config",
        default="config/kaggle_set_b.yaml",
        help="Path to Set B YAML configuration.",
    )
    parser.add_argument(
        "--manifest-root",
        default=None,
        help="Override local manifest root for staged-file SHA-256 checking.",
    )
    parser.add_argument(
        "--datasets-md",
        default="DATASETS.md",
        help="Path to DATASETS.md.",
    )
    parser.add_argument(
        "--rights-md",
        default="docs/DATA_RIGHTS_SET_B.md",
        help="Path to docs/DATA_RIGHTS_SET_B.md.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(Path(args.config))
    audit_cfg = config["audit"]
    probes = list(audit_cfg["required_ignored_probes"])
    forbidden_prefixes = list(audit_cfg["forbidden_path_prefixes"])
    forbidden_extensions = list(audit_cfg["forbidden_extensions"])
    max_bytes = int(audit_cfg.get("max_tracked_file_bytes", 5242880))
    manifest_root = Path(args.manifest_root or config["paths"]["manifest_root"])

    violations: list[str] = []
    warnings: list[str] = []

    # 1. Verify .gitignore coverage
    missing_ignores = check_gitignore_probes(probes)
    for probe in missing_ignores:
        violations.append(f"Path not gitignored: {probe}")

    # 2. Check git status, staged files, and tracked files for forbidden paths/extensions
    status_paths = parse_git_status_paths(_git_lines(["git", "status", "--short"]))
    staged_paths = _git_lines(["git", "diff", "--cached", "--name-only"])
    tracked_paths = _git_lines(["git", "ls-files"])

    for label, path_list in (
        ("git_status", status_paths),
        ("git_staged", staged_paths),
        ("git_tracked", tracked_paths),
    ):
        for item in find_forbidden_paths(path_list, forbidden_prefixes, forbidden_extensions):
            violations.append(f"[{label}] {item['path']} ({item['reason']})")

    # 3. Check staged files against local manifest hashes (if manifests exist)
    manifest_hashes = load_local_manifest_hashes(manifest_root)
    if manifest_hashes and staged_paths:
        for rel in staged_paths:
            fp = Path(rel)
            if not fp.is_file():
                continue
            digest = sha256_file(fp).lower()
            if digest in manifest_hashes:
                violations.append(
                    f"[staged_hash_match] {rel} matches SHA-256 recorded in local Set B manifest."
                )

    # 4. Report tracked files > 5 MB; fail if newly staged file > 5 MB
    staged_set = {normalize_repo_path(p) for p in staged_paths}
    large_tracked: list[tuple[str, int]] = []
    for rel in tracked_paths:
        fp = Path(rel)
        if not fp.is_file():
            continue
        sz = int(fp.stat().st_size)
        if sz > max_bytes:
            large_tracked.append((rel, sz))
            if normalize_repo_path(rel) in staged_set:
                violations.append(f"[staged_large_file] {rel} ({sz} bytes > {max_bytes})")
    for rel in staged_paths:
        norm = normalize_repo_path(rel)
        if norm in {normalize_repo_path(x[0]) for x in large_tracked}:
            continue
        fp = Path(rel)
        if fp.is_file():
            sz = int(fp.stat().st_size)
            if sz > max_bytes:
                violations.append(f"[staged_large_file] {rel} ({sz} bytes > {max_bytes})")

    if large_tracked:
        for rel, sz in sorted(large_tracked):
            warnings.append(f"Tracked file exceeds {max_bytes} bytes: {rel} ({sz} bytes)")

    # 5. Verify rights documentation
    doc_issues = check_rights_docs(Path(args.datasets_md), Path(args.rights_md))
    violations.extend(doc_issues)

    # Report
    print(f"Set B Audit Summary:")
    print(f"  Gitignore probes checked: {len(probes)}")
    print(f"  Local manifest hashes loaded: {len(manifest_hashes)}")
    print(f"  Tracked files > {max_bytes} bytes: {len(large_tracked)}")
    for warning in warnings:
        print(f"  WARNING: {warning}")
    if violations:
        print(f"  FAIL: {len(violations)} violation(s) found:")
        for v in violations:
            print(f"    - {v}")
        return 1

    print("  PASS: 0 violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
