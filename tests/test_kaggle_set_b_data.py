"""Synthetic-fixture-only unit tests for Kaggle Set B data pipeline."""

from __future__ import annotations

import json
import math
import stat
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import kaggle_set_b_audit as audit_mod  # noqa: E402
import kaggle_set_b_convert as conv_mod  # noqa: E402
import kaggle_set_b_inventory as inv_mod  # noqa: E402

CONFIG_PATH = REPO_ROOT / "config" / "kaggle_set_b.yaml"


def _load_cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _make_image(path: Path, size: tuple[int, int] = (100, 80), color: tuple[int, int, int] = (20, 100, 40)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="JPEG", quality=95)


# 1. Coordinate conversion
def test_coord_conversion_exact() -> None:
    box, reason = conv_mod.convert_box_to_yolo(
        left=10, top=20, width=20, height=16, img_w=100, img_h=80
    )
    assert reason is None
    assert box is not None
    xc, yc, wn, hn = box
    assert math.isclose(xc, 0.20, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(yc, 0.35, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(wn, 0.20, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(hn, 0.20, rel_tol=0, abs_tol=1e-9)


# 2. Validation drops (no silent clipping)
def test_coord_validation_drops_and_tolerance() -> None:
    # Too narrow / too short
    assert conv_mod.convert_box_to_yolo(10, 10, 3, 10, 100, 80) == (None, "width_below_min")
    assert conv_mod.convert_box_to_yolo(10, 10, 10, 3, 100, 80) == (None, "height_below_min")
    # Non-finite
    assert conv_mod.convert_box_to_yolo(float("nan"), 10, 10, 10, 100, 80) == (None, "non_finite_coord")
    assert conv_mod.convert_box_to_yolo(10, float("inf"), 10, 10, 100, 80) == (None, "non_finite_coord")
    # Out of bounds beyond 1px tolerance (must NOT silently clip)
    assert conv_mod.convert_box_to_yolo(-2, 10, 10, 10, 100, 80, coordinate_tolerance_px=1) == (None, "out_of_bounds")
    assert conv_mod.convert_box_to_yolo(92, 10, 10, 10, 100, 80, coordinate_tolerance_px=1) == (None, "out_of_bounds")
    assert conv_mod.convert_box_to_yolo(10, -2, 10, 10, 100, 80, coordinate_tolerance_px=1) == (None, "out_of_bounds")
    assert conv_mod.convert_box_to_yolo(10, 72, 10, 10, 100, 80, coordinate_tolerance_px=1) == (None, "out_of_bounds")
    # Within 1px tolerance is accepted without silent clipping
    box, reason = conv_mod.convert_box_to_yolo(-1, 10, 10, 10, 100, 80, coordinate_tolerance_px=1)
    assert reason is None
    assert box is not None
    assert math.isclose(box[0], 0.04, abs_tol=1e-9)
    assert math.isclose(box[2], 0.10, abs_tol=1e-9)


# 3. Still label policy + unknown fail closed
def test_still_label_policy_and_unknown_fails() -> None:
    cfg = _load_cfg()
    policy = cfg["still_label_actions"]
    assert conv_mod.apply_still_label_policy("Helmet", policy) == "keep"
    assert conv_mod.apply_still_label_policy("Helmet-Blurred", policy) == "keep"
    assert conv_mod.apply_still_label_policy("Helmet-Difficult", policy) == "keep"
    assert conv_mod.apply_still_label_policy("Helmet-Partial", policy) == "keep"
    assert conv_mod.apply_still_label_policy("Helmet-Sideline", policy) == "drop"

    with pytest.raises(ValueError, match="Unknown label"):
        conv_mod.apply_still_label_policy("Helmet-UnknownType", policy)
    with pytest.raises(ValueError, match="Missing/NaN"):
        conv_mod.apply_still_label_policy(float("nan"), policy)


# 4. Video identity and visibility policy
def test_video_identity_and_visibility_policy() -> None:
    cfg = _load_cfg()
    drop_ids = set(cfg["video_drop_identities"])
    vis_pol = cfg["video_visibility_policy"]

    assert conv_mod.filter_video_box({"label": "H00"}, drop_ids, vis_pol) == (False, "dropped_identity")
    assert conv_mod.filter_video_box({"label": "V00"}, drop_ids, vis_pol) == (False, "dropped_identity")
    assert conv_mod.filter_video_box({"label": "H90", "isSidelinePlayer": True}, drop_ids, vis_pol) == (
        False,
        "sideline_player",
    )
    assert conv_mod.filter_video_box({"label": "H90", "isSidelinePlayer": False}, drop_ids, vis_pol) == (
        True,
        "keep",
    )
    assert conv_mod.filter_video_box({"label": "V72", "visibility": 0}, drop_ids, vis_pol) == (
        False,
        "low_visibility",
    )
    assert conv_mod.filter_video_box({"label": "V72", "visibility": 2}, drop_ids, vis_pol) == (
        True,
        "keep",
    )
    assert conv_mod.filter_video_box({"label": "V72", "visibility": float("nan")}, drop_ids, vis_pol) == (
        True,
        "keep",
    )


# 5. Deterministic hash assignment
def test_deterministic_split_hash_assignment() -> None:
    g = "nfl_kaggle_helmet|57503|000116"
    s1, b1 = conv_mod.assign_split(g, seed=20270102)
    s2, b2 = conv_mod.assign_split(g, seed=20270102)
    assert (s1, b1) == (s2, b2)
    assert s1 in ("train", "val", "test_gold")
    assert 0 <= b1 < 10000

    # Different seed shifts buckets across a group sample
    buckets_a = [conv_mod.assign_split(f"nfl_kaggle_helmet|57503|{i:06d}", seed=20270102)[1] for i in range(20)]
    buckets_b = [conv_mod.assign_split(f"nfl_kaggle_helmet|57503|{i:06d}", seed=20270103)[1] for i in range(20)]
    assert buckets_a != buckets_b


# 6. Sideline and Endzone same play always share split
def test_sideline_and_endzone_same_play_same_split() -> None:
    m_end = conv_mod.parse_still_filename("57503_000116_Endzone_frame443.jpg", "nfl_kaggle_helmet")
    m_side = conv_mod.parse_still_filename("57503_000116_Sideline_frame012.jpg", "nfl_kaggle_helmet")
    assert m_end["group_key"] == m_side["group_key"] == "nfl_kaggle_helmet|57503|000116"
    assert conv_mod.assign_split(m_end["group_key"], 20270102) == conv_mod.assign_split(
        m_side["group_key"], 20270102
    )


# 7. Duplicate cluster leakage checker fails closed
def test_leakage_checker_fails_on_overlap() -> None:
    clean = [
        {"group_key": "g1", "sha256": "aaa", "original_filename": "a.jpg", "duplicate_cluster_id": "c1", "split": "train"},
        {"group_key": "g2", "sha256": "bbb", "original_filename": "b.jpg", "duplicate_cluster_id": "c2", "split": "val"},
    ]
    conv_mod.check_leakage(clean)

    for bad_field, bad_val in (
        ("group_key", "g1"),
        ("sha256", "aaa"),
        ("original_filename", "a.jpg"),
        ("duplicate_cluster_id", "c1"),
    ):
        leaky = [
            {"group_key": "g1", "sha256": "aaa", "original_filename": "a.jpg", "duplicate_cluster_id": "c1", "split": "train"},
            {"group_key": "g2", "sha256": "bbb", "original_filename": "b.jpg", "duplicate_cluster_id": "c2", "split": "test_gold"},
        ]
        leaky[1][bad_field] = bad_val
        with pytest.raises(ValueError, match=f"leakage detected on {bad_field!r}"):
            conv_mod.check_leakage(leaky)


# 8. End-to-end synthetic arithmetic reconciliation & dedupe
def test_synthetic_conversion_reconciliation_and_dedupe(tmp_path: Path) -> None:
    cfg = _load_cfg()
    raw_root = tmp_path / "raw"
    proc_root = tmp_path / "processed"
    man_root = tmp_path / "manifests"

    ha_dir = raw_root / "nfl-health-and-safety-helmet-assignment" / "extracted"
    id_dir = raw_root / "nfl-impact-detection" / "extracted"

    img_a = "57503_000116_Endzone_frame443.jpg"
    img_b = "57503_000116_Sideline_frame100.jpg"
    img_c = "57504_000200_Endzone_frame005.jpg"
    img_missing = "57509_000999_Sideline_frame001.jpg"

    _make_image(ha_dir / "images" / img_a, size=(100, 80), color=(10, 80, 20))
    _make_image(ha_dir / "images" / img_b, size=(100, 80), color=(20, 90, 30))
    _make_image(ha_dir / "images" / img_c, size=(100, 80), color=(30, 100, 40))
    # Byte-identical duplicate of img_a placed inside id_dir
    (id_dir / "images").mkdir(parents=True, exist_ok=True)
    (id_dir / "images" / img_a).write_bytes((ha_dir / "images" / img_a).read_bytes())

    rows = [
        # img_a: 2 kept, 1 sideline drop, 1 width_below_min invalid drop
        {"image": img_a, "label": "Helmet", "left": 20, "width": 10, "top": 30, "height": 12},
        {"image": img_a, "label": "Helmet-Partial", "left": 50, "width": 12, "top": 10, "height": 14},
        {"image": img_a, "label": "Helmet-Sideline", "left": 5, "width": 10, "top": 5, "height": 10},
        {"image": img_a, "label": "Helmet-Blurred", "left": 10, "width": 2, "top": 10, "height": 10},
        # img_b: 1 kept
        {"image": img_b, "label": "Helmet-Difficult", "left": 40, "width": 10, "top": 20, "height": 10},
        # img_c: 1 kept
        {"image": img_c, "label": "Helmet", "left": 60, "width": 10, "top": 40, "height": 10},
        # missing image: 1 row
        {"image": img_missing, "label": "Helmet", "left": 10, "width": 10, "top": 10, "height": 10},
    ]
    df = pd.DataFrame(rows)
    ha_csv = ha_dir / "image_labels.csv"
    id_csv = id_dir / "image_labels.csv"
    df.to_csv(ha_csv, index=False, lineterminator="\n")
    id_csv.write_bytes(ha_csv.read_bytes())

    report = conv_mod.convert_helmet_stills(
        config=cfg,
        raw_root=raw_root,
        processed_root=proc_root,
        manifest_root=man_root,
        label_policy_version="set_b_helmet_v1",
        split_seed=20270102,
        overwrite=True,
    )

    rec = report["reconciliation"]
    assert rec["input_csv_rows_raw"] == 14
    assert rec["deduped_csv_file_rows"] == 7
    assert rec["unique_csv_rows"] == 7
    assert rec["rows_for_present_images"] == 6
    assert rec["rows_for_missing_images"] == 1
    assert rec["kept_boxes"] == 4
    assert rec["dropped_policy_boxes"] == 1
    assert rec["dropped_invalid_boxes"] == 1
    assert rec["images_written"] == 3
    assert rec["images_skipped_duplicate"] == 1
    assert report["leakage_checks"]["passed"] is True

    # img_a and img_b must share the same split
    split_lines = [
        json.loads(line)
        for line in (man_root / "split_manifest.local.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    by_name = {entry["original_filename"]: entry for entry in split_lines}
    assert by_name[img_a]["split"] == by_name[img_b]["split"]
    assert by_name[img_a]["duplicate_sources"] == [f"id:{img_a}"]

    # Lane B must refuse cleanly when frame index convention is unverified
    exit_code = conv_mod.main(["--lane", "helmet_video_frames", "--allow-tmp-output"])
    assert exit_code == 2


# 9. Deterministic 6-decimal YOLO row sorting
def test_deterministic_yolo_sorting_six_decimals() -> None:
    rows = [
        {"top": 30, "left": 20, "height": 12, "width": 10, "label": "Helmet", "xc": 0.25, "yc": 0.45, "wn": 0.1, "hn": 0.15},
        {"top": 10, "left": 50, "height": 14, "width": 12, "label": "Helmet-Partial", "xc": 0.56, "yc": 0.2125, "wn": 0.12, "hn": 0.175},
        {"top": 10, "left": 50, "height": 14, "width": 12, "label": "Helmet-Blurred", "xc": 0.56, "yc": 0.2125, "wn": 0.12, "hn": 0.175},
    ]
    lines = conv_mod.format_yolo_rows(rows)
    assert lines == [
        "0 0.560000 0.212500 0.120000 0.175000",
        "0 0.560000 0.212500 0.120000 0.175000",
        "0 0.250000 0.450000 0.100000 0.150000",
    ]
    # Reversing input order yields identical output
    assert conv_mod.format_yolo_rows(list(reversed(rows))) == lines


# 10. Audit path checker flags forbidden staged paths and extensions
def test_audit_flags_forbidden_paths(tmp_path: Path) -> None:
    cfg = _load_cfg()
    audit_cfg = cfg["audit"]
    sample_paths = [
        "scripts/kaggle_set_b_audit.py",
        "data/raw/kaggle/nfl-impact-detection/image_labels.csv",
        "data/processed/kaggle_set_b/helmet_stills_yolo/images/train/ha_deadbeef.jpg",
        "artifacts/kaggle_set_b/run1/best.pt",
        "docs/demo_clip.mp4",
    ]
    violations = audit_mod.find_forbidden_paths(
        sample_paths,
        audit_cfg["forbidden_path_prefixes"],
        audit_cfg["forbidden_extensions"],
    )
    flagged = {v["path"] for v in violations}
    assert "scripts/kaggle_set_b_audit.py" not in flagged
    assert "data/raw/kaggle/nfl-impact-detection/image_labels.csv" in flagged
    assert "data/processed/kaggle_set_b/helmet_stills_yolo/images/train/ha_deadbeef.jpg" in flagged
    assert "artifacts/kaggle_set_b/run1/best.pt" in flagged
    assert "docs/demo_clip.mp4" in flagged

    # Rights doc check detects missing wording
    bad_datasets = tmp_path / "DATASETS.md"
    bad_rights = tmp_path / "DATA_RIGHTS_SET_B.md"
    bad_datasets.write_text("# Datasets\n", encoding="utf-8")
    bad_rights.write_text("# Rights\n", encoding="utf-8")
    issues = audit_mod.check_rights_docs(bad_datasets, bad_rights)
    assert len(issues) >= 3


# 11. Archive member traversal and symlink checks
def test_zip_member_traversal_and_symlink_rejected(tmp_path: Path) -> None:
    dest = tmp_path / "extract"
    dest.mkdir()

    unsafe_names = [
        "../evil.txt",
        "sub/../../escape.txt",
        "/etc/passwd",
        "\\windows\\system32\\cmd.exe",
        "C:\\evil.txt",
        "D:relative.txt",
    ]
    for name in unsafe_names:
        info = zipfile.ZipInfo(name)
        with pytest.raises(ValueError):
            inv_mod.validate_zip_member(info, dest)

    # Null-byte member (set directly since ZipInfo.__init__ truncates at NUL)
    nul_info = zipfile.ZipInfo("placeholder.txt")
    nul_info.filename = "bad\x00name.txt"
    with pytest.raises(ValueError, match="null-byte"):
        inv_mod.validate_zip_member(nul_info, dest)

    # Symlink member rejected
    symlink_info = zipfile.ZipInfo("link.txt")
    symlink_info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with pytest.raises(ValueError, match="symlink"):
        inv_mod.validate_zip_member(symlink_info, dest)

    # Safe member accepted and extracted cleanly
    zpath = tmp_path / "ok.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("images/sample.txt", "hello")
    res = inv_mod.safe_extract_zip(zpath, dest)
    assert res["extracted_files"] == 1
    assert (dest / "images" / "sample.txt").read_text(encoding="utf-8") == "hello"

    # Malicious zip refused completely without writing outside dest
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../outside.txt", "nope")
    with pytest.raises(ValueError, match="path-traversal"):
        inv_mod.safe_extract_zip(bad_zip, dest)
    assert not (tmp_path / "outside.txt").exists()


# 12. Gold manifest hash sensitivity
def test_gold_manifest_hash_sensitivity() -> None:
    base = [
        {
            "image_id": "ha_1111111111111111",
            "processed_filename": "ha_1111111111111111.jpg",
            "label_filename": "ha_1111111111111111.txt",
            "sha256": "a" * 64,
            "label_sha256": "b" * 64,
            "group_key": "nfl_kaggle_helmet|57503|000116",
            "source_code": "ha",
            "kept_boxes": 5,
        },
        {
            "image_id": "ha_2222222222222222",
            "processed_filename": "ha_2222222222222222.jpg",
            "label_filename": "ha_2222222222222222.txt",
            "sha256": "c" * 64,
            "label_sha256": "d" * 64,
            "group_key": "nfl_kaggle_helmet|57504|000200",
            "source_code": "ha",
            "kept_boxes": 3,
        },
    ]
    h_base = conv_mod.compute_gold_manifest_hash(base)
    # Order invariant
    assert conv_mod.compute_gold_manifest_hash(list(reversed(base))) == h_base

    # Sensitive to image hash, label hash, box count, and membership
    mod_img = [dict(base[0], sha256="f" * 64), base[1]]
    mod_lbl = [dict(base[0], label_sha256="e" * 64), base[1]]
    mod_cnt = [dict(base[0], kept_boxes=6), base[1]]
    assert conv_mod.compute_gold_manifest_hash(mod_img) != h_base
    assert conv_mod.compute_gold_manifest_hash(mod_lbl) != h_base
    assert conv_mod.compute_gold_manifest_hash(mod_cnt) != h_base
    assert conv_mod.compute_gold_manifest_hash(base[:1]) != h_base
