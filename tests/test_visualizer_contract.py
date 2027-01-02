import csv
import json
import os
import shutil
import cv2
import numpy as np
import pytest
from scripts.build_visualizer_release import buildRelease
from src.exportStaticVisualizer import (
  DISPLAY_CROPS,
  REAL_BROADCAST_EXAMPLES,
  buildRecord,
)


DATA_JSON_PATH = os.path.join("docs", "visualizer", "data.json")
RELEASE_JSON_PATH = os.path.join("docs", "visualizer", "release.json")
RIGHTS_CSV_PATH = os.path.join("docs", "samples_real", "rights.csv")

EXPECTED_TOP_KEYS = {
  "schemaVersion",
  "releaseId",
  "mode",
  "sampleCount",
  "broadcastCount",
  "syntheticCount",
  "baseRates",
  "perClassBaseRates",
  "visionSummary",
  "plays",
}
EXPECTED_HEADS = ("isPass", "manZone", "coverage", "blitz", "shell", "runBox", "runFront")
EXPECTED_PLAY_KEYS = {
  "id",
  "name",
  "source",
  "label",
  "assets",
  "situation",
  "model",
  "detection",
  "provenance",
}
EXPECTED_MODEL_KEYS = {
  "runPass",
  "defensiveLook",
  "coverageTop5PlusOther",
  "rankedPlays",
  "rationale",
}
EXPECTED_DETECTION_KEYS = {
  "nOffense",
  "nDefense",
  "nPlayers",
  "exact11v11",
  "degraded",
  "qualityGate",
  "stageUsed",
  "modelIdentity",
  "mappingMethod",
  "coordinates",
  "evidence",
}

PINNED_HERO_MODEL_VALUES = {
  "ten_lv_3rd_and_6": {
    "runPassPass": 0.9197,
    "shellSingleHigh": 0.5375,
    "manZoneZone": 0.7761,
    "blitzNoBlitz": 0.9526,
    "topCoverageKey": "Cover-2",
    "topCoverageVal": 0.4971,
  },
  "ten_lv_3rd_and_1": {
    "runPassPass": 0.3460,
    "shellSingleHigh": 0.6518,
    "manZoneMan": 0.7365,
    "blitzBlitz": 0.7841,
    "topCoverageKey": "Cover-1",
    "topCoverageVal": 0.4355,
  },
  "ten_lv_1st_and_10": {
    "runPassPass": 0.5355,
    "shellOther": 0.5830,
    "manZoneMan": 0.5356,
    "blitzBlitz": 0.8711,
    "topCoverageKey": "Cover-1",
    "topCoverageVal": 0.4053,
  },
}


def _load_data():
  with open(DATA_JSON_PATH, "r", encoding="utf-8") as f:
    return json.load(f)


def test_top_level_schema_v2_keys_and_counts():
  data = _load_data()
  assert set(data.keys()) == EXPECTED_TOP_KEYS
  assert data["schemaVersion"] == 2
  assert data["mode"] == "recorded-visualizer"
  assert data["sampleCount"] == 11
  assert data["broadcastCount"] == 3
  assert data["syntheticCount"] == 8
  assert len(data["plays"]) == 11
  assert data["releaseId"].startswith("part16-")


def test_base_rates_and_per_class_base_rates_shape():
  data = _load_data()
  base_rates = data["baseRates"]
  per_class = data["perClassBaseRates"]
  assert set(base_rates.keys()) == set(EXPECTED_HEADS)
  assert set(per_class.keys()) == set(EXPECTED_HEADS)
  for head in EXPECTED_HEADS:
    br = base_rates[head]
    pc = per_class[head]
    assert set(br.keys()) == {"label", "n", "rate"}
    assert set(pc.keys()) == {"n", "rates"}
    assert br["n"] == pc["n"]
    assert abs(sum(pc["rates"].values()) - 1.0) <= 0.002, f"{head} base rates sum drift"
    assert abs(pc["rates"][br["label"]] - br["rate"]) <= 0.0001, f"{head} rate mismatch"


def test_play_contract_and_assets_exist():
  data = _load_data()
  for play in data["plays"]:
    assert set(play.keys()) == EXPECTED_PLAY_KEYS
    assert set(play["model"].keys()) == EXPECTED_MODEL_KEYS
    assert set(play["detection"].keys()) == EXPECTED_DETECTION_KEYS
    assets = play["assets"]
    for path_key in ("framePath", "overlayPath", "thumbPath"):
      rel = assets[path_key]
      full = os.path.join("docs", rel)
      assert os.path.exists(full), f"Missing asset {full}"
      assert os.path.getsize(full) > 0, f"Empty asset {full}"
    frame_img = cv2.imread(os.path.join("docs", assets["framePath"]))
    assert frame_img is not None
    assert frame_img.shape[1] == assets["imageWidth"]
    assert frame_img.shape[0] == assets["imageHeight"]
    if play["source"] == "broadcast":
      x0, y0, x1, y1 = DISPLAY_CROPS[play["id"]]
      assert play["provenance"]["displayCrop"] == [x0, y0, x1, y1]
      assert assets["imageWidth"] == (x1 - x0)
      assert assets["imageHeight"] == (y1 - y0)


def test_probability_sums_and_coverage_other_bucket():
  data = _load_data()
  for play in data["plays"]:
    model = play["model"]
    assert abs(sum(model["runPass"].values()) - 1.0) <= 0.002, play["id"]
    for head, dist in model["defensiveLook"].items():
      assert abs(sum(dist.values()) - 1.0) <= 0.002, f"{play['id']} {head}"
    cov_top = model["coverageTop5PlusOther"]
    assert "Other" in cov_top, f"{play['id']} missing Other bucket"
    assert abs(sum(cov_top.values()) - 1.0) <= 0.002, f"{play['id']} covTop5"


def test_hero_model_values_pinned():
  data = _load_data()
  by_id = {p["id"]: p for p in data["plays"]}
  tol = 0.00005
  for play_id, expected in PINNED_HERO_MODEL_VALUES.items():
    model = by_id[play_id]["model"]
    dl = model["defensiveLook"]
    assert abs(model["runPass"]["Pass"] - expected["runPassPass"]) <= tol, play_id
    if "shellSingleHigh" in expected:
      assert abs(dl["shell"]["Single-High"] - expected["shellSingleHigh"]) <= tol, play_id
    if "shellOther" in expected:
      assert abs(dl["shell"]["Other"] - expected["shellOther"]) <= tol, play_id
    if "manZoneZone" in expected:
      assert abs(dl["manZone"]["Zone"] - expected["manZoneZone"]) <= tol, play_id
    if "manZoneMan" in expected:
      assert abs(dl["manZone"]["Man"] - expected["manZoneMan"]) <= tol, play_id
    if "blitzNoBlitz" in expected:
      assert abs(dl["blitz"]["NoBlitz"] - expected["blitzNoBlitz"]) <= tol, play_id
    if "blitzBlitz" in expected:
      assert abs(dl["blitz"]["Blitz"] - expected["blitzBlitz"]) <= tol, play_id
    cov_key = expected["topCoverageKey"]
    assert abs(model["coverageTop5PlusOther"][cov_key] - expected["topCoverageVal"]) <= tol, play_id


def test_rights_csv_matches_broadcast_plays():
  data = _load_data()
  broadcast_names = {p["name"] for p in data["plays"] if p["source"] == "broadcast"}
  with open(RIGHTS_CSV_PATH, "r", encoding="utf-8", newline="") as f:
    rows = {r["file"]: r for r in csv.DictReader(f)}
  assert broadcast_names.issubset(set(rows.keys()))
  for name in broadcast_names:
    row = rows[name]
    assert row["game"] == "TEN @ LV"
    assert row["game_date"] == "2026-12-27"
    assert row["broadcast"] == "FOX NFL"


def test_exporter_rejects_missing_broadcast_frame(tmp_path):
  with pytest.raises(FileNotFoundError):
    buildRecord(
      pipe=None,
      playIdKey="missing_frame",
      path=str(tmp_path / "does_not_exist.jpg"),
      situation=REAL_BROADCAST_EXAMPLES[0]["situation"],
      label="missing",
      source="broadcast",
      outDir=str(tmp_path),
      provenance=REAL_BROADCAST_EXAMPLES[0]["provenance"],
      autoExtract=False,
    )


def test_exporter_rejects_broadcast_auto_extract_and_override(tmp_path):
  img_path = REAL_BROADCAST_EXAMPLES[0]["path"]
  sit = dict(REAL_BROADCAST_EXAMPLES[0]["situation"])
  prov = REAL_BROADCAST_EXAMPLES[0]["provenance"]

  with pytest.raises(ValueError, match="autoExtract=False"):
    buildRecord(
      pipe=None,
      playIdKey="ten_lv_3rd_and_6",
      path=img_path,
      situation=sit,
      label="bad",
      source="broadcast",
      outDir=str(tmp_path),
      provenance=prov,
      autoExtract=True,
    )

  class _OverridePipe:
    def predictFromImage(self, imgBgr, situation, quietStyle=True, autoExtract=False):
      fake_sit = dict(situation)
      fake_sit["down"] = 1  # Override broadcast ground truth
      return {
        "ok": True,
        "overlay": np.zeros_like(imgBgr),
        "nOffense": 11,
        "nDefense": 11,
        "nPlayers": 22,
        "exact11v11": True,
        "runPass": {"Pass": 0.5, "Run": 0.5},
        "defensiveLook": {"coverage": {"Cover-3": 0.5, "Other": 0.5}},
        "rankedPlays": [],
        "rationale": [],
        "offCoords": [],
        "defCoords": [],
        "boxCoords": {},
        "evidence": {"degraded": False},
        "autoSituation": fake_sit,
      }

  with pytest.raises(ValueError, match="overrode broadcast situation field"):
    buildRecord(
      pipe=_OverridePipe(),
      playIdKey="ten_lv_3rd_and_6",
      path=img_path,
      situation=sit,
      label="override",
      source="broadcast",
      outDir=str(tmp_path),
      provenance=prov,
      autoExtract=False,
    )


def test_release_script_idempotent(tmp_path):
  tmp_docs = tmp_path / "docs"
  shutil.copytree("docs", tmp_docs)

  assert buildRelease(docsDir=str(tmp_docs), check=False) == 0
  first_bytes = {
    rel: (tmp_docs / rel).read_bytes()
    for rel in ("index.html", "visualizer/data.json", "visualizer/release.json")
  }
  assert buildRelease(docsDir=str(tmp_docs), check=True) == 0
  assert buildRelease(docsDir=str(tmp_docs), check=False) == 0
  second_bytes = {
    rel: (tmp_docs / rel).read_bytes()
    for rel in ("index.html", "visualizer/data.json", "visualizer/release.json")
  }
  assert first_bytes == second_bytes
